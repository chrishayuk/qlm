//! The copy read's model data.

use crate::bounds;
use crate::state::Mode;
use qlm_program::template::ContentHasher;

/// Features that do not depend on the running evidences: best score, log largest copy mass, entropy, match weight.
pub const FIXED_FEATURES: usize = 4;

/// Everything a copy read is made of. Matrices are row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct CopyParams {
    /// Width of the evidence distribution (the base words and END).
    pub words: usize,
    /// The word a spelled-out word is on the graph; never copied.
    pub unknown: u32,
    /// The origins a copied word may have.
    pub sources: Vec<Mode>,
    /// State columns.
    pub state: usize,
    /// `state` means.
    pub mean: Vec<f64>,
    /// `state` × `k`.
    pub projection: Vec<f64>,
    pub k: usize,
    /// 2`k` × `a`.
    pub address: Vec<f64>,
    pub a: usize,
    /// One per feature ([`FIXED_FEATURES`] + one per rate).
    pub feature_mean: Vec<f64>,
    pub feature_scale: Vec<f64>,
    /// The bias, then one weight per feature.
    pub gate: Vec<f64>,
    /// The gate's logit is clipped to ± this.
    pub logit_clip: f64,
    /// The copy acts when the gate is above this.
    pub threshold: f64,
    /// Decay of each running evidence.
    pub rates: Vec<f64>,
    /// δ is clipped to ± this.
    pub delta_clip: f64,
    /// Added to the copy mass before its log.
    pub copy_floor: f64,
    /// Floor of the evidence log-probabilities in the entropy.
    pub entropy_floor: f64,
    /// Added to the mixed probabilities before their log.
    pub tiny: f64,
    /// The most words a document may hold for this read (its traversal and work are bounded by it).
    pub max_words: usize,
    /// The position node's dense row holding the state.
    pub state_row: String,
    /// The position node's dense row holding the evidence distribution (log-probabilities over `words`).
    pub evidence_row: String,
    /// Prefix of what the read keeps on Token nodes: rows `<label>.projection`, `<label>.address`,
    /// `<label>.running`, `<label>.gate`, and the relation `<label>.read`.
    pub label: String,
    /// The meaning of a copy read ([`super::COPY_READ_SEMANTICS`]) that the gate was fitted under. Provenance, not
    /// part of the content id: the read runs under the engine's meaning, and a reader compares the two. A section
    /// that does not record it was fitted before it was recorded, under [`FITTED_BEFORE_RECORDED`].
    pub fitted_under: String,
}

/// The meaning every copy read was fitted under before `fitted_under` was recorded (B2Y's gate, among others).
pub const FITTED_BEFORE_RECORDED: &str = "qlm-block/copy-read/1";

/// What every recorded meaning of a copy read starts with.
const SEMANTICS_PREFIX: &str = "qlm-block/copy-read/";

/// The most probability that `tiny` may add over all words together.
const MOST_ADDED: f64 = 1e-6;

impl CopyParams {
    pub fn features(&self) -> usize {
        FIXED_FEATURES + self.rates.len()
    }

    /// Checks shapes and that every number is finite.
    pub fn check(&self) -> Result<(), String> {
        let version = self.fitted_under.strip_prefix(SEMANTICS_PREFIX);
        if !version.is_some_and(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit())) {
            return Err(format!(
                "copy read: fitted_under {:?} is not a copy read's meaning",
                self.fitted_under
            ));
        }
        let f = self.features();
        let shapes = [
            ("mean", self.mean.len(), self.state),
            ("projection", self.projection.len(), self.state * self.k),
            ("address", self.address.len(), 2 * self.k * self.a),
            ("feature_mean", self.feature_mean.len(), f),
            ("feature_scale", self.feature_scale.len(), f),
            ("gate", self.gate.len(), f + 1),
        ];
        for (name, got, want) in shapes {
            if got != want {
                return Err(format!(
                    "copy read: {name} has {got} values, expected {want}"
                ));
            }
        }
        if [self.words, self.state, self.k, self.a, self.max_words].contains(&0) {
            return Err("copy read: words, state, k, a and max_words are positive".into());
        }
        if self.state_row.is_empty() || self.evidence_row.is_empty() || self.label.is_empty() {
            return Err("copy read: the row names and the label are not empty".into());
        }
        // the rows it keeps on the Tokens are made from it, and those never depend on a distribution
        if !self.state_row.starts_with(crate::token_graph::BLOCK_PREFIX) {
            return Err(format!(
                "copy read: its state row {:?} is not a row of the block",
                self.state_row
            ));
        }
        if self.unknown as usize >= self.words {
            return Err("copy read: the unknown word is one of the words".into());
        }
        if self.sources.is_empty() {
            return Err("copy read: at least one origin to copy from".into());
        }
        let scalars = [
            self.logit_clip,
            self.threshold,
            self.delta_clip,
            self.copy_floor,
            self.entropy_floor,
            self.tiny,
        ];
        let all = (self.mean.iter())
            .chain(&self.projection)
            .chain(&self.address)
            .chain(&self.feature_mean)
            .chain(&self.gate)
            .chain(&self.rates)
            .chain(&scalars);
        bounds::numbers("copy read", all)?;
        bounds::divisors("copy read: a feature scale", &self.feature_scale)?;
        if !(self.copy_floor > 0.0
            && self.tiny > 0.0
            && self.logit_clip > 0.0
            && self.delta_clip > 0.0)
        {
            return Err("copy read: the floors and clips are positive".into());
        }
        if self.tiny * self.words as f64 > MOST_ADDED {
            return Err(
                "copy read: tiny, added to every word, changes the sum of the probabilities".into(),
            );
        }
        if self.rates.iter().any(|r| !(0.0..=1.0).contains(r)) {
            return Err("copy read: a rate of decay outside [0, 1]".into());
        }
        Ok(())
    }

    /// Every item of the model data, numbers by their bits.
    pub fn content_into(&self, h: &mut ContentHasher) {
        for n in [
            self.words,
            self.unknown as usize,
            self.state,
            self.k,
            self.a,
            self.max_words,
        ] {
            h.n(n as u64);
        }
        for t in [&self.state_row, &self.evidence_row, &self.label] {
            h.text(t);
        }
        h.n(self.sources.len() as u64);
        self.sources.iter().for_each(|m| h.text(m.name()));
        let arrays: [&[f64]; 7] = [
            &self.mean,
            &self.projection,
            &self.address,
            &self.feature_mean,
            &self.feature_scale,
            &self.gate,
            &self.rates,
        ];
        for a in arrays {
            h.n(a.len() as u64);
            a.iter().for_each(|&x| h.f64(x));
        }
        for x in [
            self.logit_clip,
            self.threshold,
            self.delta_clip,
            self.copy_floor,
            self.entropy_floor,
            self.tiny,
        ] {
            h.f64(x);
        }
    }
}

impl CopyParams {
    /// The name of something the read keeps on Token nodes.
    /// The names, under this read's label, of everything it writes on the graph (all derived).
    pub fn written(&self) -> Vec<String> {
        WRITTEN.iter().map(|w| self.row(w)).collect()
    }

    pub fn row(&self, what: &str) -> String {
        format!("{}.{what}", self.label)
    }
}

/// What the copy read writes on the graph, by name under its label ([`CopyParams::row`]): the projection, address,
/// running-evidence and gate rows, and the relation of a read to its source.
pub const PROJECTION: &str = "projection";
pub const ADDRESS: &str = "address";
pub const RUNNING: &str = "running";
pub const GATE: &str = "gate";
pub const READ: &str = "read";
pub const WRITTEN: [&str; 5] = [PROJECTION, ADDRESS, RUNNING, GATE, READ];
