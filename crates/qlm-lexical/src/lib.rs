//! Research-only lexical representation. A pinned graph revision is authoritative.
//! The byte trie, word index and prompt counts are disposable projections of it.
#![forbid(unsafe_code)]
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};
mod audit;
pub use audit::{Audit, Witness};
mod compact;
mod error;
mod graph;
mod probability;
mod rule;
mod words;
pub use error::Error;
use error::{rejected, storage};
use probability::Counts;
pub use probability::{ControlScores, Distribution, SourceEvidence, EOS};
pub use rule::Rule;
pub type Result<T> = std::result::Result<T, Error>;
pub type Cancel<'a> = &'a dyn Fn() -> bool;
fn check(cancel: Cancel) -> Result<()> {
    if cancel() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

/// A prompt is caller evidence. Reading it creates no training observation.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PromptWord {
    pub start: usize,
    pub end: usize,
    pub identity: String,
    pub prompt_identity: String,
}

/// One nonempty half-open byte interval in an ordered observation. The identity
/// binds exact contents, independent of the occurrence and revision.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Occurrence {
    pub pin: String,
    pub story: usize,
    pub start: usize,
    pub end: usize,
    pub identity: String,
}
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Evidence {
    pub key: Vec<u8>,
    pub train: u32,
    pub checks: u32,
    pub gain: f64,
    /// Passed the local predictive screen, independent of withdrawal.
    pub passes_screen: bool,
    /// May contribute to the joint predictor at matching prefixes.
    pub contributes: bool,
}
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Score {
    pub bytes: usize,
    pub bits: f64,
    pub stop_bits: f64,
    pub bits_per_byte: Option<f64>,
}
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub enum Stop {
    EndStory,
    ByteLimit,
}
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Generation {
    pub text: String,
    pub stop: Stop,
}
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub enum Source {
    Words,
    Prompt,
    Frequency,
    Utility,
    Longest,
    Joint,
    Spelling,
}
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Proposal {
    pub form: String,
    pub probability: f64,
    pub sources: Vec<Source>,
    pub pin: String,
    pub identity: String,
    pub prompt_identity: String,
    pub prompt_ranges: Vec<(usize, usize)>,
}
struct Span {
    trie: compact::Trie,
    base: Distribution,
    marginal: Counts,
}
pub struct Model {
    pin: String,
    corpus: compact::Corpus,
    span: Span,
    words: words::Words,
    disabled: Vec<Vec<u8>>,
    sources: Vec<SourceEvidence>,
    active_sources: Vec<bool>,
    mixture: probability::Mixture,
    rule: Rule,
}
pub const MAX_STORIES: usize = 100_000;
pub const MAX_STORY_BYTES: usize = 8192;
pub const MAX_PREFIX_BYTES: usize = 16384;
pub const MAX_GENERATED_BYTES: usize = 8192;
/// Longest recorded suffix key.
pub const MAX_SPAN_BYTES: usize = 16;
/// Standing changes in one commit.
pub const MAX_CHANGES: usize = 65536;
/// Held-out occurrences one explicit key audit may return.
pub const MAX_AUDIT_WITNESSES: usize = 65536;
/// Story bytes, counting one separator per story.
const MAX_OBSERVATION_BYTES: usize = 160_000_000;
const MAX_WORDS: usize = 24_000_000;
/// Suffix index nodes, including the root.
const MAX_TRIE_NODES: usize = 40_000_000;
const MAX_WORD_LOOKUP_BYTES: usize = 128;

impl Model {
    pub fn build(path: &Path, stories: &[String]) -> Result<String> {
        Self::build_with(path, stories, &|| false)
    }
    /// Fit the standard rule and publish the first revision.
    pub fn build_with(path: &Path, stories: &[String], cancel: Cancel) -> Result<String> {
        if path.exists() {
            return Err(Error::Request("destination exists"));
        }
        Self::build_ruled(path, stories, &Rule::standard(stories.len()), cancel)
    }
    /// Fit a supplied rule. The rule is written to the graph and every later
    /// computation on the revision reads it from there.
    pub fn build_ruled(
        path: &Path,
        stories: &[String],
        rule: &Rule,
        cancel: Cancel,
    ) -> Result<String> {
        if path.exists() {
            return Err(Error::Request("destination exists"));
        }
        let corpus = compact::Corpus::new(stories, cancel)?;
        // A first fit measures at the boundary its own proportion gives.
        if rule.fit_denominator == 0
            || rule.fit_stories as u128
                != corpus.len() as u128 * rule.fit_numerator as u128 / rule.fit_denominator as u128
        {
            return Err(Error::Request("fit boundary does not follow the rule"));
        }
        let fit = compact::build(&corpus, rule, cancel)?;
        graph::create(path, &corpus, &fit, rule, cancel)
    }
    pub fn open(path: &Path, pin: &str) -> Result<Self> {
        Self::open_with(path, pin, &|| false)
    }
    /// Recover the observed head after interruption. Writes still compare
    /// against the live head.
    pub fn open_head(path: &Path, cancel: Cancel) -> Result<Self> {
        check(cancel)?;
        Self::open_with(path, &graph::head(path)?, cancel)
    }
    /// Build the predictor from the pinned declarations alone. The schema,
    /// types, totals and reachability are checked. The stored evidence is
    /// taken as stated. Use verify to compare it with a replay.
    pub fn open_with(path: &Path, pin: &str, cancel: Cancel) -> Result<Self> {
        let graph::Snapshot {
            corpus,
            span,
            disabled,
            sources,
            rule,
            words,
            mixture,
        } = graph::open(path, pin, cancel)?;
        Ok(Self {
            pin: pin.to_owned(),
            corpus,
            span,
            words,
            disabled,
            active_sources: sources.iter().map(|s| s.contributes).collect(),
            mixture,
            sources,
            rule,
        })
    }
    /// Refit the pinned stories under the pinned rule and refuse unless every
    /// count, measurement and contribution equals the stored declaration.
    /// Standing is a decision, not a measurement, and is not replayed.
    pub fn verify(path: &Path, pin: &str, cancel: Cancel) -> Result<()> {
        graph::verify(path, pin, cancel)
    }
    pub fn append(path: &Path, pin: &str, additional: &[String]) -> Result<String> {
        Self::append_with(path, pin, additional, &|| false)
    }
    /// Refit the extended stories under the parent's rule. Measurements are
    /// republished from the observations. Standing is kept.
    pub fn append_with(
        path: &Path,
        pin: &str,
        additional: &[String],
        cancel: Cancel,
    ) -> Result<String> {
        compact::Corpus::new(additional, cancel)?;
        graph::append(path, pin, additional, cancel)
    }
    pub fn set_span(path: &Path, pin: &str, key: &[u8], enabled: bool) -> Result<String> {
        Self::set_spans_with(path, pin, &[(key, enabled)], &|| false)
    }
    /// One atomic commit against the live head. A key may occur once, and
    /// every request must change standing. A key's span is found by following
    /// its parent links backwards, one span per byte; no other span is read.
    pub fn set_spans_with(
        path: &Path,
        pin: &str,
        changes: &[(&[u8], bool)],
        cancel: Cancel,
    ) -> Result<String> {
        if !(1..=MAX_CHANGES).contains(&changes.len()) {
            return Err(Error::Budget("change budget"));
        }
        let mut seen = std::collections::BTreeSet::new();
        for &(key, _) in changes {
            check(cancel)?;
            if key.is_empty() || key.len() > MAX_SPAN_BYTES || !seen.insert(key) {
                return Err(Error::Request("invalid or duplicate key"));
            }
        }
        graph::switch(path, pin, changes, cancel)
    }
    /// Permit or withdraw word sources by name, in one atomic commit against
    /// the live head. Every request must change standing.
    pub fn set_sources_with(
        path: &Path,
        pin: &str,
        changes: &[(&str, bool)],
        cancel: Cancel,
    ) -> Result<String> {
        let mut seen = std::collections::BTreeSet::new();
        if changes.is_empty()
            || changes.len() > 17
            || !changes.iter().all(|&(name, _)| seen.insert(name))
        {
            return Err(Error::Request("invalid or duplicate source"));
        }
        graph::switch_sources(path, pin, changes, cancel)
    }
    /// The word and prompt sources in blending order, each with its stated
    /// evidence, screen decision and whether it currently votes.
    pub fn sources(&self) -> &[SourceEvidence] {
        &self.sources
    }
    pub fn pin(&self) -> &str {
        &self.pin
    }
    /// The parameters this revision declares. They drive every computation.
    pub fn rule(&self) -> &Rule {
        &self.rule
    }
    /// The ordered observations, borrowed from the single stored copy.
    pub fn stories(&self) -> Vec<&str> {
        self.corpus.stories().collect()
    }
    /// All withdrawn keys, in byte order.
    pub fn withdrawals(&self) -> &[Vec<u8>] {
        &self.disabled
    }
    fn story(&self, i: usize) -> Result<&[u8]> {
        self.corpus.bytes(i).ok_or(Error::Request("unknown story"))
    }
    pub fn occurrence(&self, story: usize, start: usize, end: usize) -> Result<Occurrence> {
        let bytes = self
            .story(story)?
            .get(start..end)
            .filter(|x| !x.is_empty())
            .ok_or(Error::Request("invalid occurrence"))?;
        Ok(Occurrence {
            story,
            start,
            end,
            identity: graph::digest(bytes),
            pin: self.pin.clone(),
        })
    }
    pub fn resolve(&self, occ: &Occurrence) -> Result<&[u8]> {
        if self.occurrence(occ.story, occ.start, occ.end)? != *occ {
            return Err(Error::Request("occurrence mismatch"));
        }
        Ok(&self.story(occ.story)?[occ.start..occ.end])
    }
    /// Inspect whole-word addresses in an untrained prompt, using byte offsets.
    pub fn prompt_words(&self, prompt: &str) -> Result<Vec<PromptWord>> {
        if prompt.len() > MAX_PREFIX_BYTES {
            return Err(Error::Budget("prefix byte budget"));
        }
        let p = prompt.as_bytes();
        let prompt_identity = graph::digest(p);
        Ok(byte_ranges(p)
            .map(|(start, end)| PromptWord {
                start,
                end,
                identity: graph::digest(&p[start..end]),
                prompt_identity: prompt_identity.clone(),
            })
            .collect())
    }
    pub fn words(&self, story: usize) -> Result<Vec<Occurrence>> {
        byte_ranges(self.story(story)?)
            .map(|(i, j)| self.occurrence(story, i, j))
            .collect()
    }
    pub fn spans_at(&self, story: usize, end: usize) -> Result<Vec<Evidence>> {
        let p = self
            .story(story)?
            .get(..end)
            .ok_or(Error::Request("span endpoint"))?;
        Ok((1..=end.min(self.rule.maximum_bytes))
            .filter_map(|n| self.span.trie.evidence(&p[end - n..]))
            .collect())
    }
    pub fn evidence(&self, key: &[u8]) -> Option<Evidence> {
        if key.is_empty() || key.len() > self.rule.maximum_bytes {
            return None;
        }
        self.span.trie.evidence(key)
    }
}

fn byte_ranges(p: &[u8]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < p.len() && p[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < p.len() && !p[i].is_ascii_whitespace() {
            i += 1;
        }
        (i > start).then_some((start, i))
    })
}

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Model>()
};

#[cfg(test)]
mod tests;
