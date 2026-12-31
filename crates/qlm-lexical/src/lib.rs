//! Research-only lexical representation. A verified graph revision is authoritative.
//! The byte trie, word index and prompt counts are disposable projections.
#![forbid(unsafe_code)]
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};
mod audit;
pub use audit::{Audit, Witness};
mod compact;
mod graph;
mod probability;
pub use probability::{ControlScores, Distribution, EOS};
use probability::{Counts, MAX};
pub type Result<T> = std::result::Result<T, String>;
pub type Cancel<'a> = &'a dyn Fn() -> bool;
fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
fn check(cancel: Cancel) -> Result<()> {
    if cancel() {
        Err("cancelled".into())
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
    keys: Vec<Vec<u8>>,
    base: Distribution,
    marginal: Counts,
}
pub struct Model {
    pin: String,
    docs: Vec<String>,
    span: Span,
    words: compact::Starts,
    disabled: Vec<Vec<u8>>,
}
pub const MAX_STORIES: usize = 100000;
pub const MAX_STORY_BYTES: usize = 8192;
pub const MAX_PREFIX_BYTES: usize = 16384;
pub const MAX_GENERATED_BYTES: usize = 8192;

fn validate(docs: &[String], cancel: Cancel) -> Result<()> {
    check(cancel)?;
    if docs.is_empty() || docs.len() > MAX_STORIES {
        return Err("story count budget".into());
    }
    let mut bytes = 0;
    let mut words = 0;
    for doc in docs {
        check(cancel)?;
        if doc.len() > MAX_STORY_BYTES {
            return Err("story byte budget".into());
        }
        bytes += doc.len() + 1;
        words += doc.split_ascii_whitespace().count();
        if bytes > 160_000_000 || words > 24_000_000 {
            return Err("observation budget".into());
        }
    }
    Ok(())
}
impl Model {
    pub fn build(path: &Path, stories: &[String]) -> Result<String> {
        Self::build_with(path, stories, &|| false)
    }
    pub fn build_with(path: &Path, stories: &[String], cancel: Cancel) -> Result<String> {
        if path.exists() {
            return Err("destination exists".into());
        }
        Self::write(path, None, stories, cancel)
    }
    fn write(
        path: &Path,
        parent: Option<&str>,
        stories: &[String],
        cancel: Cancel,
    ) -> Result<String> {
        validate(stories, cancel)?;
        let span = compact::build(stories, cancel)?;
        graph::raw_save(path, stories, &span, parent, cancel)
    }
    pub fn open(path: &Path, pin: &str) -> Result<Self> {
        Self::open_with(path, pin, &|| false)
    }
    /// Recover the observed head after interruption. Replays the same verified
    /// snapshot as an explicit pin. Writes still compare against the live head.
    pub fn open_head(path: &Path, cancel: Cancel) -> Result<Self> {
        check(cancel)?;
        Self::open_with(path, &graph::head(path)?, cancel)
    }
    pub fn open_with(path: &Path, pin: &str, cancel: Cancel) -> Result<Self> {
        let graph::Snapshot {
            docs,
            span,
            disabled,
        } = graph::verified(path, pin, cancel)?;
        let words = compact::Starts::new(&docs, cancel)?;
        Ok(Self {
            pin: pin.to_owned(),
            docs,
            span,
            words,
            disabled,
        })
    }
    pub fn append(path: &Path, pin: &str, additional: &[String]) -> Result<String> {
        Self::append_with(path, pin, additional, &|| false)
    }
    pub fn append_with(
        path: &Path,
        pin: &str,
        additional: &[String],
        cancel: Cancel,
    ) -> Result<String> {
        validate(additional, cancel)?;
        let graph::Snapshot { mut docs, .. } = graph::verified(path, pin, cancel)?;
        if docs.len() + additional.len() > MAX_STORIES {
            return Err("story count budget".into());
        }
        docs.extend_from_slice(additional);
        Self::write(path, Some(pin), &docs, cancel)
    }
    pub fn set_span(path: &Path, pin: &str, key: &[u8], enabled: bool) -> Result<String> {
        Self::set_span_with(path, pin, key, enabled, &|| false)
    }
    pub fn set_span_with(
        path: &Path,
        pin: &str,
        key: &[u8],
        enabled: bool,
        cancel: Cancel,
    ) -> Result<String> {
        Self::set_spans_with(path, pin, &[(key, enabled)], cancel)
    }
    /// One atomic commit. A key may occur once, and every request must change standing.
    pub fn set_spans_with(
        path: &Path,
        pin: &str,
        changes: &[(&[u8], bool)],
        cancel: Cancel,
    ) -> Result<String> {
        Self::check_request(changes, cancel)?;
        let snapshot = graph::verified(path, pin, cancel)?;
        Self::check_standing(&snapshot.span, &snapshot.disabled, changes, cancel)?;
        graph::switch(path, pin, changes, cancel)
    }
    /// Change standing against this fully audited immutable revision. Only
    /// touched Core objects are hashed again. A stale live head is rejected.
    /// The resulting revision still requires a full audit before prediction.
    pub fn edit_verified(
        &self,
        path: &Path,
        changes: &[(&[u8], bool)],
        cancel: Cancel,
    ) -> Result<String> {
        Self::check_request(changes, cancel)?;
        Self::check_standing(&self.span, &self.disabled, changes, cancel)?;
        graph::switch(path, &self.pin, changes, cancel)
    }
    fn check_request(changes: &[(&[u8], bool)], cancel: Cancel) -> Result<()> {
        if !(1..=65536).contains(&changes.len()) {
            return Err("change budget".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for &(key, _) in changes {
            check(cancel)?;
            if key.is_empty() || key.len() > MAX || !seen.insert(key) {
                return Err("invalid or duplicate key".into());
            }
        }
        Ok(())
    }
    fn check_standing(
        span: &Span,
        disabled: &[Vec<u8>],
        changes: &[(&[u8], bool)],
        cancel: Cancel,
    ) -> Result<()> {
        for &(key, enable) in changes {
            check(cancel)?;
            let withdrawn = disabled.binary_search_by(|k| k.as_slice().cmp(key)).is_ok();
            if enable != withdrawn || span.trie.evidence(key).is_none() {
                return Err("invalid authority change".into());
            }
        }
        Ok(())
    }
    pub fn pin(&self) -> &str {
        &self.pin
    }
    pub fn stories(&self) -> &[String] {
        &self.docs
    }
    /// All withdrawn keys, in byte order.
    pub fn withdrawals(&self) -> &[Vec<u8>] {
        &self.disabled
    }
    /// First withdrawn key, if any. Use withdrawals for the complete set.
    pub fn withdrawn(&self) -> Option<&[u8]> {
        self.disabled.first().map(Vec::as_slice)
    }
    fn story(&self, i: usize) -> Result<&[u8]> {
        self.docs
            .get(i)
            .map(|s| s.as_bytes())
            .ok_or_else(|| "unknown story".into())
    }
    pub fn occurrence(&self, story: usize, start: usize, end: usize) -> Result<Occurrence> {
        let bytes = self
            .story(story)?
            .get(start..end)
            .filter(|x| !x.is_empty())
            .ok_or("invalid occurrence")?;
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
            return Err("occurrence mismatch".into());
        }
        Ok(&self.story(occ.story)?[occ.start..occ.end])
    }
    /// Inspect whole-word addresses in an untrained prompt, using byte offsets.
    pub fn prompt_words(&self, prompt: &str) -> Result<Vec<PromptWord>> {
        if prompt.len() > MAX_PREFIX_BYTES {
            return Err("prefix byte budget".into());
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
        let p = self.story(story)?.get(..end).ok_or("span endpoint")?;
        Ok((1..=end.min(MAX))
            .filter_map(|n| self.span.trie.evidence(&p[end - n..]))
            .collect())
    }
    pub fn evidence(&self, key: &[u8]) -> Option<Evidence> {
        if key.is_empty() || key.len() > MAX {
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

#[cfg(test)]
mod tests;
