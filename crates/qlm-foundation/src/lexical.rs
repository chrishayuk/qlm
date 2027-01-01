//! The lexical model, selected separately. The default Foundation model is unchanged.
//! All operations read one pinned graph. Editing a graph yields a new pin.
pub use qlm_lexical::{
    Audit, Cancel, Distribution, Error, Evidence, Generation, Occurrence, PromptWord, Proposal,
    Result, Rule, Score, Source, SourceEvidence, Stop, Witness, EOS, MAX_GENERATED_BYTES,
    MAX_PREFIX_BYTES, MAX_SPAN_BYTES, MAX_STORIES, MAX_STORY_BYTES,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::path::Path;

pub struct Model(qlm_lexical::Model);
impl Model {
    pub fn fit(path: &Path, stories: &[String], cancel: Cancel) -> Result<String> {
        qlm_lexical::Model::build_with(path, stories, cancel)
    }
    /// Build the predictor from the pinned declarations. The stored evidence
    /// is taken as stated. Call verify to compare it with a replay.
    pub fn open(path: &Path, pin: &str, cancel: Cancel) -> Result<Self> {
        qlm_lexical::Model::open_with(path, pin, cancel).map(Self)
    }
    /// Refit the pinned stories under the pinned rule and refuse any difference.
    pub fn verify(path: &Path, pin: &str, cancel: Cancel) -> Result<()> {
        qlm_lexical::Model::verify(path, pin, cancel)
    }
    /// Verify the current revision for recovery without changing its authority.
    pub fn open_head(path: &Path, cancel: Cancel) -> Result<Self> {
        qlm_lexical::Model::open_head(path, cancel).map(Self)
    }
    pub fn append(path: &Path, parent: &str, stories: &[String], cancel: Cancel) -> Result<String> {
        qlm_lexical::Model::append_with(path, parent, stories, cancel)
    }
    pub fn set_span(
        path: &Path,
        parent: &str,
        key: &[u8],
        enabled: bool,
        cancel: Cancel,
    ) -> Result<String> {
        qlm_lexical::Model::set_spans_with(path, parent, &[(key, enabled)], cancel)
    }
    /// Apply all withdrawals and restorations together against one parent.
    pub fn set_spans(
        path: &Path,
        pin: &str,
        changes: &[(&[u8], bool)],
        cancel: Cancel,
    ) -> Result<String> {
        qlm_lexical::Model::set_spans_with(path, pin, changes, cancel)
    }
    pub fn withdrawals(&self) -> &[Vec<u8>] {
        self.0.withdrawals()
    }
    /// Permit or withdraw word and prompt sources by name against one parent.
    pub fn set_sources(
        path: &Path,
        pin: &str,
        changes: &[(&str, bool)],
        cancel: Cancel,
    ) -> Result<String> {
        qlm_lexical::Model::set_sources_with(path, pin, changes, cancel)
    }
    /// The word and prompt sources in blending order, with their stated evidence.
    pub fn sources(&self) -> &[SourceEvidence] {
        self.0.sources()
    }
    pub fn pin(&self) -> &str {
        self.0.pin()
    }
    pub fn stories(&self) -> Vec<&str> {
        self.0.stories()
    }
    /// The parameters this revision declares and computes with.
    pub fn rule(&self) -> &Rule {
        self.0.rule()
    }
    pub fn occurrence(&self, story: usize, start: usize, end: usize) -> Result<Occurrence> {
        self.0.occurrence(story, start, end)
    }
    pub fn resolve(&self, occurrence: &Occurrence) -> Result<&[u8]> {
        self.0.resolve(occurrence)
    }
    pub fn prompt_words(&self, prompt: &str) -> Result<Vec<PromptWord>> {
        self.0.prompt_words(prompt)
    }
    pub fn audit(&self, key: &[u8], limit: usize, cancel: Cancel) -> Result<Audit> {
        self.0.audit_with(key, limit, cancel)
    }
    pub fn words(&self, story: usize) -> Result<Vec<Occurrence>> {
        self.0.words(story)
    }
    pub fn evidence(&self, key: &[u8]) -> Option<Evidence> {
        self.0.evidence(key)
    }
    pub fn spans_at(&self, story: usize, end: usize) -> Result<Vec<Evidence>> {
        self.0.spans_at(story, end)
    }
    pub fn predict(&self, prefix: &[u8]) -> Result<Distribution> {
        self.0.predict(prefix)
    }
    pub fn score(&self, text: &str, cancel: Cancel) -> Result<Score> {
        self.0.score_with(text, cancel)
    }
    pub fn proposals(&self, prompt: &str, cancel: Cancel) -> Result<Vec<Proposal>> {
        self.0.proposals_with(prompt, cancel)
    }
    pub fn generate(
        &self,
        prompt: &str,
        max_bytes: usize,
        seed: Option<u64>,
        cancel: Cancel,
    ) -> Result<Generation> {
        self.0.generate_with(prompt, max_bytes, seed, cancel)
    }
    /// Execute a reversible intervention on one prefix at the current head.
    /// Each publication is separate. After publication an error includes the last known pin. Recover with open_head.
    pub fn probe_span(&self, path: &Path, key: &str, stop: Cancel) -> Result<Value> {
        if key.is_empty() || key.len() > MAX_SPAN_BYTES {
            return Err(Error::Request("invalid span length"));
        }
        if stop() {
            return Err(Error::Cancelled);
        }
        let before = self.predict(key.as_bytes())?;
        if !self.evidence(key.as_bytes()).is_some_and(|e| e.contributes) {
            return Ok(json!({"key":key,"status":"unavailable"}));
        }
        let off = Self::set_span(path, self.pin(), key.as_bytes(), false, stop)?;
        let after_off = |e: Error| Error::Other(format!("{e} (withdrawal published at {off})"));
        let mid = Self::open(path, &off, stop)
            .and_then(|m| m.predict(key.as_bytes()))
            .map_err(after_off)?;
        let on = Self::set_span(path, &off, key.as_bytes(), true, stop).map_err(after_off)?;
        let restored = Self::open(path, &on, stop)
            .and_then(|m| m.predict(key.as_bytes()))
            .map_err(|e| Error::Other(format!("{e} (restoration published at {on})")))?;
        if before.map(f64::to_bits) != restored.map(f64::to_bits) {
            return Err(Error::Other(format!("restoration mismatch at {on}")));
        }
        Ok(
            json!({"key":key,"status":"restored","withdrawn_pin":off,"restored_pin":on,
            "before":before.as_slice(),"withdrawn":mid.as_slice(),"restored":restored.as_slice()}),
        )
    }
    /// Pair complete stories in a single traversal. Each story starts with an empty prefix.
    /// The caller provides the same raw inputs to both frozen predictors.
    pub fn compare(&self, other: &Self, stories: &[String], cancel: Cancel) -> Result<Comparison> {
        if stories.is_empty() || stories.len() > MAX_STORIES {
            return Err(Error::Budget("comparison story count"));
        }
        let mut left = Vec::with_capacity(stories.len());
        let mut right = Vec::with_capacity(stories.len());
        let mut bytes = 0;
        let mut before_bits = 0.;
        let mut after_bits = 0.;
        for (i, text) in stories.iter().enumerate() {
            let a = self.score(text, cancel)?;
            let b = other.score(text, cancel)?;
            let id = format!("{i}/{:02x?}", knotrail::pin(text.as_bytes()));
            left.push((id.clone(), Some(-a.bits)));
            right.push((id, Some(-b.bits)));
            bytes += a.bytes;
            before_bits += a.bits;
            after_bits += b.bits;
        }
        let m = knotrail_learn::qualify_scores(&left, &right).map_err(|e| e.to_string())?;
        Ok(Comparison {
            before: self.pin().to_owned(),
            after: other.pin().to_owned(),
            bytes,
            before_bits,
            after_bits,
            improved: m.improved,
            degraded: m.degraded,
            equal: m.equal,
            gain_bits: m.gross_gain,
            loss_bits: m.gross_loss,
        })
    }
}
#[derive(Debug, Serialize)]
pub struct Comparison {
    pub before: String,
    pub after: String,
    pub bytes: usize,
    pub before_bits: f64,
    pub after_bits: f64,
    pub improved: usize,
    pub degraded: usize,
    pub equal: usize,
    pub gain_bits: f64,
    pub loss_bits: f64,
}

/// Fully paired teacher-forced diagnostics. The pin and counterfactual
/// permissions are fixed before scoring. No comparison grants authority.
impl Model {
    pub fn score_ladder(&self, panel: &[String], seed: u64, cancel: Cancel) -> Result<Value> {
        let rows = self.0.score_controls(panel, seed, cancel)?;
        let (recorded, passing_screen) = self.0.inventory();
        let bytes: usize = rows.iter().map(|r| r.full.bytes).sum();
        let ids: Vec<_> = panel
            .iter()
            .enumerate()
            .map(|(i, text)| format!("{i}/{:02x?}", knotrail::pin(text.as_bytes())))
            .collect();
        let b: Vec<_> = ids
            .iter()
            .cloned()
            .zip(rows.iter().map(|r| Some(-r.full.bits)))
            .collect();
        let measure = |scores: Vec<&Score>| -> Result<Value> {
            let bits: f64 = scores.iter().map(|s| s.bits).sum();
            let stops: f64 = scores.iter().map(|s| s.stop_bits).sum();
            let a: Vec<_> = ids
                .iter()
                .cloned()
                .zip(scores.iter().map(|s| Some(-s.bits)))
                .collect();
            let m = knotrail_learn::qualify_scores(&a, &b).map_err(|e| e.to_string())?;
            Ok(
                json!({"bits":bits,"stop_bits":stops,"bits_per_byte":if bytes == 0 { None } else { Some(bits/bytes as f64) },
                "full_vs_arm":{"improved":m.improved,"degraded":m.degraded,"equal":m.equal,
                "saved_bits":m.gross_gain,"lost_bits":m.gross_loss,"net":m.net}}),
            )
        };
        let mut arms = serde_json::Map::new();
        for (name, values) in [
            ("uniform", rows.iter().map(|r| &r.uniform).collect()),
            ("marginal", rows.iter().map(|r| &r.marginal).collect()),
            ("fourgram", rows.iter().map(|r| &r.fourgram).collect()),
            ("disabled", rows.iter().map(|r| &r.disabled).collect()),
            ("prompt", rows.iter().map(|r| &r.prompt).collect()),
            ("all", rows.iter().map(|r| &r.all).collect()),
            ("charged", rows.iter().map(|r| &r.charged).collect()),
            ("shuffled", rows.iter().map(|r| &r.shuffled).collect()),
            ("full", rows.iter().map(|r| &r.full).collect()),
        ] {
            if cancel() {
                return Err(Error::Cancelled);
            }
            arms.insert(name.into(), measure(values)?);
        }
        Ok(
            json!({"pin":self.pin(),"fit":self.stories().len(),"recorded":recorded,"passing_screen":passing_screen,"charged_keys":rows[0].charged_keys,
            "stories":panel.len(),"bytes":bytes,"seed":seed,"arms":arms}),
        )
    }
}
