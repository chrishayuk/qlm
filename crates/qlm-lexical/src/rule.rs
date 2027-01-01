//! Supplied learner parameters. A fit writes them to the predictor node.
//! Every later computation reads them back from the pinned graph.
use super::{Error, Result, MAX_SPAN_BYTES, MAX_WORD_LOOKUP_BYTES};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Rule {
    /// Proportion of ordered stories that propose keys and supply screen counts.
    pub fit_numerator: u64,
    pub fit_denominator: u64,
    /// The boundary this revision's evidence was measured at.
    pub fit_stories: usize,
    /// Fit occurrences needed to record a key.
    pub minimum_train: u32,
    /// Held-out occurrences needed before a key can pass the screen.
    pub minimum_checks: u32,
    /// A key passes when its cumulative gain over the deployed shorter suffixes exceeds this.
    pub gain_above_bits: f64,
    pub maximum_bytes: usize,
    /// Pseudo-count given to the earlier estimate for each distinct observed outcome.
    pub smoothing: f64,
    /// Added to every legal outcome before normalising.
    pub floor: f64,
    /// Share of the span estimate in the joint prediction.
    pub span_weight: f64,
    /// The partial word plus preceding whole words used as historical addresses.
    pub word_contexts: usize,
    pub word_lookup_bytes: usize,
    /// Word starts a context needs before it is stored and votes.
    pub minimum_word_count: u32,
    /// Most held-out stories, taken in order from the fit boundary, that measure a word source.
    pub source_check_stories: usize,
}
impl Rule {
    pub fn standard(stories: usize) -> Self {
        Self {
            fit_numerator: 4,
            fit_denominator: 5,
            fit_stories: stories * 4 / 5,
            minimum_train: 4,
            minimum_checks: 2,
            gain_above_bits: 1.,
            maximum_bytes: MAX_SPAN_BYTES,
            smoothing: 2.,
            floor: 1e-8,
            span_weight: 0.5,
            word_contexts: 4,
            word_lookup_bytes: MAX_WORD_LOOKUP_BYTES,
            minimum_word_count: 2,
            source_check_stories: 128,
        }
    }
    /// The same rule after growth. The boundary never moves backwards.
    pub(crate) fn refit(mut self, stories: usize) -> Self {
        let split = stories as u128 * self.fit_numerator as u128 / self.fit_denominator as u128;
        self.fit_stories = self.fit_stories.max(split as usize);
        self
    }
    /// Bound every parameter before it can size a job or enter arithmetic.
    pub(crate) fn check(&self, stories: usize) -> Result<()> {
        let unit = |v: f64| v.is_finite() && (0. ..=1.).contains(&v);
        if self.fit_denominator == 0
            || self.fit_denominator > 1 << 20
            || self.fit_numerator > self.fit_denominator
            || self.fit_stories > stories
            || self.minimum_train == 0
            || !self.gain_above_bits.is_finite()
            || !(1..=MAX_SPAN_BYTES).contains(&self.maximum_bytes)
            || !(self.smoothing.is_finite() && self.smoothing > 0. && self.smoothing <= 1e6)
            || !(unit(self.floor) && self.floor > 0.)
            || !unit(self.span_weight)
            || self.word_contexts > 16
            || !(1..=MAX_WORD_LOOKUP_BYTES).contains(&self.word_lookup_bytes)
            || self.minimum_word_count == 0
            || self.source_check_stories > super::MAX_STORIES
        {
            return Err(Error::Rejected("invalid predictor rule".into()));
        }
        Ok(())
    }
}
