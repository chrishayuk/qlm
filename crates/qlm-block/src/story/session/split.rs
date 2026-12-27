//! The next distribution taken apart by the story's stores ([`StorySession::story_split`]): what the block reads
//! and what the story corrections (the sentence terms, from the story memory) make of the result. For attributing a difference between
//! two sessions to the store it comes from.

use super::StorySession;
use crate::model::Model;
use std::ops::Deref;

/// The next distribution by store: `block` is `base`;
/// `corrected` is the story corrections applied to `base` ([`StorySession::next_log_probs`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StorySplit {
    /// The block's own logits (the block state, through the readout).
    pub block: Vec<f64>,
    /// [`StorySession::base_logits`].
    pub base: Vec<f64>,
    /// [`StorySession::next_log_probs`].
    pub corrected: Vec<f64>,
}

impl<M: Deref<Target = Model> + Clone> StorySession<M> {
    /// The next distribution taken apart by store ([`StorySplit`]).
    pub fn story_split(&self) -> StorySplit {
        let block = self.sentence.next_logits().0;
        let base = self.base_logits();
        let corrected = self.corrected(base.clone());
        StorySplit {
            block,
            base,
            corrected,
        }
    }
}
