//! **Story memory.** Persistent statistical context across the sentences of a story, applied to
//! the sentence block's next-token distribution as predictive corrections ([`crate::correct`]).
//!
//! The block is sentence-level: each sentence starts afresh at START. Story memory lives above
//! it, in a [`StoryState`] (counts) read by a [`StoryMemory`] (fixed tables and five fitted
//! coefficients). Reference: `q-lm/v6/refit_h1k4.py` (`table` and `bits`: the scoring path; the
//! tables are `v6/bind_night.py`'s `trigger_pmi` and `v6/gen_bind.py`'s classes).
//!
//! ## State and transitions ([`StoryState`])
//!
//! - **Tokens.** Words 0..V and END = V. Appending a word adds it to the current sentence;
//!   appending END closes the sentence.
//! - **Sentence boundary.** At END the current sentence's words (END excluded) are folded into
//!   the story: each word's count rises by its occurrences, its last-sentence index becomes this
//!   sentence's, and a word seen for the first time joins the story's first-occurrence order.
//!   The current sentence is then empty. Story-level quantities change only here.
//! - **Story boundary.** [`StoryState::reset`] empties everything (the caller decides where
//!   stories, or evaluation chunks, begin).
//! - **Bounds.** A state holds three V1-length arrays and at most `max_tokens` appended tokens
//!   ([`StoryLimits`], caller-supplied, no default); appending past it is an error, not a
//!   truncation.
//!
//! ## The corrections, in order ([`StoryMemory::log_probs`])
//!
//! At a position of sentence k (k earlier sentences in the story), from base logits z:
//! 1. evidence `bt · trig`, trig_w the mean, over the story's distinct content (non-stop) words u
//!    in first-occurrence order, of the trigger table's row u (PMI(u → w), clipped at 0);
//! 2. evidence `Σ_w (bs if stop(w) else bc) · log(1 + n_w)`, n_w the story count (saturating);
//! 3. evidence `-b_in · log(1 + m_w)`, m_w the count of w earlier in the current sentence;
//! 4. softmax;
//! 5. redistribution, strength b2, of the mean signed table row over the stopwords whose last
//!    occurrence is sentence k - 1 (the previous sentence), within the fixed classes (class
//!    masses preserved). Skipped when there are no such stopwords or b2 = 0.
//!
//! This is the reference's scoring order. With no earlier sentence and an empty current sentence
//! every term is zero and the distribution is the block's.
//!
//! 6. the sentence-opening operator ([`Opening`], optional): at the first token of sentence k >= 1,
//!    `+ weight · delta`, renormalised.
//!
//! ## The story read ([`StoryRead`], optional)
//!
//! Besides the corrections, which act on the distribution, a model may read the story's recent
//! sentences into the block's state: cross-sentence attention, added to the read columns before
//! the interaction block and the readout (see `read.rs`). It is a part of the model
//! ([`crate::Model::with_story_read`]), independent of [`StoryMemory`]; story execution supplies
//! its candidates from the [`StoryState`].
//!
//! ## Checkpoint (`config.story`, requires `story/1`)
//!
//! `config.story`: `{"version": 1, "classes": C, "status": "...", "params": {"cache_content",
//! "cache_stop", "trigger", "signed", "in_sentence"}}`, the coefficients as decimal strings
//! (hashed manifests hold no floats). Arrays: `story_stop` (V1, 0 or 1), `story_classes` (V1,
//! class ids), and the two V1 x V1 tables in CSR form, `story_{trigger,signed}_{indptr,indices,
//! data}`. A checkpoint with a story section must list `story/1` in `config.requires`, so an
//! engine without story memory refuses it rather than silently scoring sentence by sentence.

mod admission;
mod features;
mod load;
mod read;
mod session;
mod state;
mod table;

pub use admission::StoryAdmission;
pub use features::{story_features, FeatureRow};
pub use read::{DistanceParts, StoryContext, StoryRead, StoryReadParts};
pub use session::{
    index_names, score_story, IndexMismatch, StorySession, StorySplit, TermKind, TermSplit,
    TERM_DECAYED, TERM_LOOKUP, UNTRACKED,
};
pub use state::{StoryError, StoryLimits, StoryState};
pub use table::SparseRows;

use crate::correct::{Classes, Correction, Evidence, Redistribution};

/// The feature a checkpoint with a story section requires.
pub const FEATURE: &str = "story/1";
/// The feature a checkpoint with a sentence-opening operator requires ([`Opening`]).
pub const OPENING_FEATURE: &str = "story-opening/1";

/// **The sentence-opening operator** (optional, `story-opening/1`): at the first token of every
/// sentence after the story's first, `log p += weight · delta` and the distribution is
/// renormalised; the last step, after the corrections above. `delta` (V1) is a statistical
/// estimate, log P(t opens a later sentence) - log P(t opens any sentence) from training stories
/// (reference: `q-lm/v6/storygen.py`'s `opening_delta` and its `open_prior` step): the sentence
/// block is trained on sentences from every position, so its opening distribution is the
/// all-sentence one, and delta moves it to the later-sentence one.
#[derive(Clone, Debug, PartialEq)]
pub struct Opening {
    pub delta: Vec<f64>,
    pub weight: f64,
    /// Free-text provenance of the table and the weight (recorded by the checkpoint).
    pub source: String,
}

/// The five fitted coefficients (reference names bc, bs, bt, b2, b_in).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoryParams {
    pub cache_content: f64,
    pub cache_stop: f64,
    pub trigger: f64,
    pub signed: f64,
    pub in_sentence: f64,
}

impl StoryParams {
    pub fn as_array(&self) -> [f64; 5] {
        [
            self.cache_content,
            self.cache_stop,
            self.trigger,
            self.signed,
            self.in_sentence,
        ]
    }
}

/// Story memory: fixed tables over V1 outcomes and the fitted coefficients.
#[derive(Clone, Debug)]
pub struct StoryMemory {
    pub params: StoryParams,
    /// Stopword mask over V1 (END included as a stopword by the reference's lexicon).
    pub stop: Vec<bool>,
    pub classes: Classes,
    /// PMI(u → w) from earlier-sentence content words, clipped at 0 (V1 x V1).
    pub trigger: SparseRows,
    /// Signed PMI(u → w) from earlier-sentence stopwords (V1 x V1).
    pub signed: SparseRows,
    /// Free-text status of the fitted coefficients, recorded by the checkpoint (e.g. exploratory).
    pub status: String,
    /// The sentence-opening operator, if the checkpoint has one.
    pub opening: Option<Opening>,
}

/// The corrections fixed for a whole sentence (they change only at sentence boundaries).
#[derive(Clone, Debug, PartialEq)]
pub struct SentenceTerms {
    /// Mean trigger row over the story's content words; `None` without any.
    pub trigger: Option<Evidence>,
    /// The saturating story counts, coefficient included.
    pub cache: Evidence,
    /// Mean signed row over the previous sentence's stopwords; `None` without any.
    pub signed: Option<Vec<f64>>,
}

impl StoryMemory {
    /// The same memory with other coefficients (the tables unchanged), for calibration: every
    /// coefficient must be finite. The status records that the coefficients were replaced.
    pub fn with_params(&self, params: StoryParams) -> Result<Self, String> {
        self.clone().into_params(params)
    }

    /// As [`StoryMemory::with_params`], consuming the memory (no copy of its tables): what a loader uses.
    pub(crate) fn into_params(mut self, params: StoryParams) -> Result<Self, String> {
        if let Some(x) = params.as_array().iter().find(|x| !x.is_finite()) {
            return Err(format!("story coefficients must be finite (got {x})"));
        }
        self.params = params;
        self.status = format!("{} (coefficients replaced)", self.status);
        Ok(self)
    }

    /// Assemble and validate: every table over `v1` outcomes, finite coefficients.
    pub fn new(
        params: StoryParams,
        stop: Vec<bool>,
        classes: Classes,
        trigger: SparseRows,
        signed: SparseRows,
        status: String,
    ) -> Result<Self, String> {
        let v1 = stop.len();
        if v1 == 0 {
            return Err("story memory over no outcomes".into());
        }
        if classes.len() != v1 {
            return Err(format!("{} classes for {v1} outcomes", classes.len()));
        }
        for (name, t) in [("trigger", &trigger), ("signed", &signed)] {
            if t.rows() != v1 || t.cols() != v1 {
                return Err(format!(
                    "the {name} table is {} x {}, not {v1} x {v1}",
                    t.rows(),
                    t.cols()
                ));
            }
        }
        if let Some(x) = params.as_array().iter().find(|x| !x.is_finite()) {
            return Err(format!("story coefficient {x} is not finite"));
        }
        Ok(StoryMemory {
            params,
            stop,
            classes,
            trigger,
            signed,
            status,
            opening: None,
        })
    }

    /// The same memory with a sentence-opening operator (or without one): `delta` over V1
    /// outcomes, every entry and the weight finite.
    pub fn with_opening(&self, opening: Option<Opening>) -> Result<Self, String> {
        self.clone().into_opening(opening)
    }

    /// As [`StoryMemory::with_opening`], consuming the memory (no copy of its tables): what a loader uses.
    pub(crate) fn into_opening(mut self, opening: Option<Opening>) -> Result<Self, String> {
        if let Some(o) = &opening {
            if o.delta.len() != self.v1() {
                return Err(format!(
                    "the opening table has {} entries, not {}",
                    o.delta.len(),
                    self.v1()
                ));
            }
            if !o.weight.is_finite() || o.delta.iter().any(|x| !x.is_finite()) {
                return Err("the opening table and weight must be finite".into());
            }
        }
        self.opening = opening;
        Ok(self)
    }

    pub fn v1(&self) -> usize {
        self.stop.len()
    }

    /// The terms fixed for the current sentence of `st` (from its completed sentences).
    pub fn sentence_terms(&self, st: &StoryState) -> SentenceTerms {
        let v1 = self.v1();
        assert_eq!(st.v1(), v1, "a story state over another vocabulary");
        let p = &self.params;
        let words = st.story_words();
        let content: Vec<usize> = words.iter().copied().filter(|&w| !self.stop[w]).collect();
        let trigger =
            (!content.is_empty()).then(|| Evidence::Dense(self.trigger.mean_of(&content)));
        let cache = Evidence::Sparse {
            idx: words.to_vec(),
            val: words
                .iter()
                .map(|&w| {
                    let c = if self.stop[w] {
                        p.cache_stop
                    } else {
                        p.cache_content
                    };
                    c * (st.count(w) as f64).ln_1p()
                })
                .collect(),
        };
        let k = st.sentences();
        let sources: Vec<usize> = if k == 0 {
            Vec::new()
        } else {
            words
                .iter()
                .copied()
                .filter(|&w| self.stop[w] && w != st.end() && st.last_sentence(w) == Some(k - 1))
                .collect()
        };
        let signed = (!sources.is_empty()).then(|| self.signed.mean_of(&sources));
        SentenceTerms {
            trigger,
            cache,
            signed,
        }
    }

    /// The corrected next-token log-probabilities at the current position of `st`, from the
    /// block's logits `z` (V1) and the sentence's terms ([`StoryMemory::sentence_terms`] of the
    /// same state, computed at the sentence's start).
    pub fn log_probs(&self, z: Vec<f64>, terms: &SentenceTerms, st: &StoryState) -> Vec<f64> {
        assert_eq!(z.len(), self.v1(), "logits over another vocabulary");
        let p = &self.params;
        let within = st.in_sentence();
        let rep = Evidence::Sparse {
            idx: within.iter().map(|&(w, _)| w).collect(),
            val: within.iter().map(|&(_, m)| (m as f64).ln_1p()).collect(),
        };
        let mut c = Correction::default();
        if let Some(t) = &terms.trigger {
            c.evidence.push((p.trigger, t));
        }
        c.evidence.push((1.0, &terms.cache));
        c.evidence.push((-p.in_sentence, &rep));
        if let Some(g) = &terms.signed {
            c.redistribute.push(Redistribution {
                classes: &self.classes,
                g,
                b: p.signed,
            });
        }
        let mut lp = c.log_probs(z);
        if let Some(o) = &self.opening {
            if st.sentences() >= 1 && st.current().is_empty() && o.weight != 0.0 {
                for (l, d) in lp.iter_mut().zip(&o.delta) {
                    *l += o.weight * d;
                }
                let s = qlm_wgraph::linalg::logsumexp(&lp);
                lp.iter_mut().for_each(|l| *l -= s);
            }
        }
        lp
    }
}
