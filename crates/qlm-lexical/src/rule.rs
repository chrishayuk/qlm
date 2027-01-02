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
    /// Kneser-Ney discounts of the span estimate for counts of one, two, and three or more.
    pub discount_one: f64,
    pub discount_two: f64,
    pub discount_more: f64,
    /// The story so far: each context of at least `story_shortest` bytes seen
    /// earlier in the prefix is a draw around the span estimate, with prior
    /// weight `story_weight` × (1 + the span's total)^`story_power` and
    /// discount `story_discount`.
    pub story_weight: f64,
    pub story_power: f64,
    pub story_discount: f64,
    pub story_shortest: usize,
    /// The two halves are blended log-linearly. A model fitted on the fit
    /// stories predicts at most `mixture_stories` check stories, each event
    /// falls in one of `mixture_levels` × `mixture_levels` cells by the largest
    /// probability of each half, and Newton's method takes `mixture_iterations`
    /// steps on the two exponents of each cell with at least `mixture_minimum`
    /// events. Each step is projected on exponents of at least 0 that sum to
    /// at most `mixture_sharpest`, so no cell is sharper than the halves'
    /// product raised to it. Other cells keep 1 − `span_weight` and `span_weight`.
    pub mixture_levels: usize,
    pub mixture_minimum: u32,
    pub mixture_iterations: u32,
    pub mixture_stories: usize,
    pub mixture_sharpest: f64,
    /// The share of the linear blend at `span_weight` kept in every prediction.
    pub mixture_guard: f64,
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
            discount_one: 0.9,
            discount_two: 1.5,
            discount_more: 2.,
            story_weight: 1.,
            story_power: 0.5,
            story_discount: 0.5,
            story_shortest: 2,
            mixture_levels: 16,
            mixture_minimum: 30,
            mixture_iterations: 8,
            mixture_stories: 2000,
            mixture_sharpest: 1.5,
            mixture_guard: 0.1,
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
            // A discount above its count would leave a negative probability.
            || !unit(self.discount_one)
            || !(self.discount_two.is_finite() && (0. ..=2.).contains(&self.discount_two))
            || !(self.discount_more.is_finite() && (0. ..=3.).contains(&self.discount_more))
            || !(self.story_weight.is_finite() && self.story_weight > 0. && self.story_weight <= 1e6)
            || !(self.story_power.is_finite() && (0. ..=2.).contains(&self.story_power))
            || !unit(self.story_discount)
            || !(1..=MAX_SPAN_BYTES).contains(&self.story_shortest)
            || !(1..=64).contains(&self.mixture_levels)
            || self.mixture_minimum == 0
            || !(1..=1000).contains(&self.mixture_iterations)
            || self.mixture_stories > super::MAX_STORIES
            || !unit(self.mixture_guard)
            || !(self.mixture_sharpest.is_finite()
                && (1. ..=crate::probability::MAX_EXPONENT).contains(&self.mixture_sharpest))
        {
            return Err(Error::Rejected("invalid predictor rule".into()));
        }
        Ok(())
    }
}
