//! The next distribution taken apart by the story's stores ([`StorySession::story_split`]): what the block reads,
//! what each readout term adds (those over decayed-mean sums apart from those over lookups alone), and what the story
//! corrections (the sentence terms, from the story memory) make of the result. For attributing a difference between
//! two sessions to the store it comes from.

use super::StorySession;
use crate::model::Model;
use crate::readout::rows::RowPart;
use std::ops::Deref;

/// Which store a readout term reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermKind {
    /// Lookups of the story's last tokens alone.
    Lookup,
    /// At least one decayed mean over the story's tokens (the decayed-mean sums).
    Decayed,
}

impl TermKind {
    /// The kind by name, as a caller reports it.
    pub fn name(self) -> &'static str {
        match self {
            TermKind::Lookup => TERM_LOOKUP,
            TermKind::Decayed => TERM_DECAYED,
        }
    }
}

/// [`TermKind::name`]'s names.
pub const TERM_LOOKUP: &str = "lookup";
pub const TERM_DECAYED: &str = "decayed";

/// One readout term's contribution to the logits.
#[derive(Clone, Debug, PartialEq)]
pub struct TermSplit {
    pub kind: TermKind,
    pub contribution: Vec<f64>,
}

/// The next distribution by store. `block` plus every term's contribution, added in order, is `base` bit for bit;
/// `corrected` is the story corrections applied to `base` ([`StorySession::next_log_probs`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StorySplit {
    /// The block's own logits (the block state with the story read, through the readout).
    pub block: Vec<f64>,
    pub terms: Vec<TermSplit>,
    /// [`StorySession::base_logits`].
    pub base: Vec<f64>,
    /// [`StorySession::next_log_probs`].
    pub corrected: Vec<f64>,
}

impl<M: Deref<Target = Model> + Clone> StorySession<M> {
    /// The next distribution taken apart by store ([`StorySplit`]).
    pub fn story_split(&self) -> StorySplit {
        let block = self.sentence.next_logits().0;
        let kinds = (self.model.readout_rows.as_ref()).map_or_else(Vec::new, |rr| {
            (rr.terms.iter())
                .map(|t| {
                    match t
                        .parts
                        .iter()
                        .any(|p| matches!(p, RowPart::DecayedMean { .. }))
                    {
                        true => TermKind::Decayed,
                        false => TermKind::Lookup,
                    }
                })
                .collect()
        });
        let terms = (kinds.into_iter().zip(self.readout_terms()))
            .map(|(kind, r)| TermSplit {
                kind,
                contribution: r.contribution,
            })
            .collect();
        let base = self.base_logits();
        let corrected = self.corrected(base.clone());
        StorySplit {
            block,
            terms,
            base,
            corrected,
        }
    }
}
