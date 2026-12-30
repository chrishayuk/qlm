//! The story's stores as indexes of its Token nodes. The Token nodes, in order (each one's token), are the story; what
//! the session keeps beside them is a cache, rebuilt from them by one implementation ([`StorySession::rebuilt`])
//! that checks the cache ([`StorySession::check_indexes`]). After an edit the stores are not patched: the session is
//! reconstructed ([`crate::compose::reconstruct`]), and [`StorySession::first_store_difference`] compares a
//! session's stores with its reconstruction's: the counts and current sentence ([`StoryState`]).

use super::StorySession;
use crate::model::Model;
use crate::story::{StoryError, StoryState};
use std::fmt;
use std::ops::Deref;

/// Which of the story's stores is not an index of its nodes ([`StorySession::check_indexes`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexMismatch {
    /// The Token nodes, read in order, are not a story the session's limits accept.
    NotAStory(StoryError),
    /// The counts or current sentence ([`StoryState`]) are not the nodes'.
    Counts,
}

impl IndexMismatch {
    /// The store that differs, by name: what a caller reports and tests by.
    pub fn store(&self) -> &'static str {
        STORE_COUNTS
    }
}

/// [`IndexMismatch::store`]'s name.
pub const STORE_COUNTS: &str = "story_state";

impl fmt::Display for IndexMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexMismatch::NotAStory(e) => write!(f, "the Token nodes are not a story: {e}"),
            IndexMismatch::Counts => f.write_str("the story's counts are not its Token nodes'"),
        }
    }
}

impl std::error::Error for IndexMismatch {}

impl<M: Deref<Target = Model> + Clone> StorySession<M> {
    /// The story state rebuilt from the token graph's nodes.
    fn rebuilt(&self) -> Result<StoryState, IndexMismatch> {
        let shared = self.sentence.token_graph().graph();
        let g = shared.borrow();
        let order = g.token_sequence().map_err(|_| IndexMismatch::Counts)?;
        let toks = order
            .iter()
            .map(|&n| g.token(n).expect("a token node") as usize);
        StoryState::of_tokens(self.model.end(), self.state.limits(), toks)
            .map_err(IndexMismatch::NotAStory)
    }

    /// Checks that the store the story keeps beside its token graph is an index of it: rebuilt from the nodes and compared whole.
    pub fn check_indexes(&self) -> Result<(), IndexMismatch> {
        match self.rebuilt()? == self.state {
            true => Ok(()),
            false => Err(IndexMismatch::Counts),
        }
    }

    /// Whether this session's store differs from `other`'s (its reconstruction), compared whole; `None`: equal.
    pub fn first_store_difference(&self, other: &Self) -> Option<IndexMismatch> {
        (self.state != other.state).then_some(IndexMismatch::Counts)
    }
}
