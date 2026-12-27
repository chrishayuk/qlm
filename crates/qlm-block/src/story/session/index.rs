//! The story's stores as indexes of its Token nodes. The Token nodes, in order (each one's token), and the Sentence
//! nodes' recorded modes are the story; what the session keeps beside them is a cache, rebuilt from them by one
//! implementation ([`StorySession::rebuilt`]) that checks the cache ([`StorySession::check_indexes`]). After an edit
//! the stores are not patched: the session is reconstructed ([`crate::compose::reconstruct`]), and
//! [`StorySession::first_store_difference`] compares a session's stores with its reconstruction's:
//! - the counts, current sentence and kept sentences ([`StoryState`]);
//! - under an admission policy, the story memory, from currently eligible sentence nodes and the current words;
//! - the sentence terms, from the memory.

use super::{terms_of, StorySession};
use crate::model::Model;
use crate::story::{SentenceTerms, StoryError, StoryState};
use std::fmt;
use std::ops::Deref;

/// Which of the story's stores is not an index of its nodes ([`StorySession::check_indexes`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexMismatch {
    /// The Token nodes, read in order, are not a story the session's limits accept.
    NotAStory(StoryError),
    /// The admitted sentences' nodes are not a story the memory's limits accept.
    MemoryNotAStory(StoryError),
    /// The counts, current sentence or kept sentences ([`StoryState`]) are not the nodes'.
    Counts,
    /// The story memory is not its admitted sentences' nodes'.
    Memory,
    /// The sentence terms are not the story memory's.
    Terms,
}

impl IndexMismatch {
    /// The store that differs, by name: what a caller reports and tests by.
    pub fn store(&self) -> &'static str {
        match self {
            IndexMismatch::NotAStory(_) | IndexMismatch::Counts => STORE_COUNTS,
            IndexMismatch::MemoryNotAStory(_) | IndexMismatch::Memory => STORE_MEMORY,
            IndexMismatch::Terms => STORE_TERMS,
        }
    }
}

/// [`IndexMismatch::store`]'s names.
pub const STORE_COUNTS: &str = "story_state";
pub const STORE_MEMORY: &str = "admitted_memory";
pub const STORE_TERMS: &str = "sentence_terms";

impl fmt::Display for IndexMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexMismatch::NotAStory(e) => write!(f, "the Token nodes are not a story: {e}"),
            IndexMismatch::MemoryNotAStory(e) => {
                write!(f, "the admitted sentences are not a story: {e}")
            }
            IndexMismatch::Counts => f.write_str("the story's counts are not its Token nodes'"),
            IndexMismatch::Memory => {
                f.write_str("the story memory is not its admitted sentences' nodes'")
            }
            IndexMismatch::Terms => f.write_str("the sentence terms are not the story memory's"),
        }
    }
}

impl std::error::Error for IndexMismatch {}

/// The story's stores rebuilt from its nodes.
struct Rebuilt {
    state: StoryState,
    memory: Option<StoryState>,
    terms: Option<SentenceTerms>,
}

impl<M: Deref<Target = Model> + Clone> StorySession<M> {
    /// The stores rebuilt from the token graph's nodes; `None` on the array path (the arrays are the story).
    fn rebuilt(&self) -> Result<Option<Rebuilt>, IndexMismatch> {
        let Some(tg) = self.sentence.token_graph() else {
            return Ok(None);
        };
        let (state, memory) = {
            let shared = tg.graph();
            let g = shared.borrow();
            let order = g.token_sequence().map_err(|_| IndexMismatch::Counts)?;
            let toks = order
                .iter()
                .map(|&n| g.token(n).expect("a token node") as usize);
            let (limits, keep) = (self.state.limits(), self.state.kept());
            let state = StoryState::of_tokens(self.model.end(), limits, keep, toks)
                .map_err(IndexMismatch::NotAStory)?;
            let memory = (self.admitted.as_ref())
                .map(|a| a.rebuilt_memory(&g, state.current()))
                .transpose()?;
            (state, memory)
        };
        let terms = terms_of(&self.model, memory.as_ref().unwrap_or(&state));
        Ok(Some(Rebuilt {
            state,
            memory,
            terms,
        }))
    }

    /// Checks that every store the story keeps beside its token graph is an index of it (graph path; on the array
    /// path the arrays are the story and there is nothing to check): each rebuilt from the nodes and compared whole.
    /// The error names the first that differs.
    pub fn check_indexes(&self) -> Result<(), IndexMismatch> {
        let Some(r) = self.rebuilt()? else {
            return Ok(());
        };
        if r.state != self.state {
            return Err(IndexMismatch::Counts);
        }
        if let (Some(m), Some(a)) = (&r.memory, &self.admitted) {
            if !m.same_story(a.memory()) {
                return Err(IndexMismatch::Memory);
            }
        }
        if r.terms != self.terms {
            return Err(IndexMismatch::Terms);
        }
        Ok(())
    }

    /// The first store in which this session differs from `other` (its reconstruction), compared whole; `None`:
    /// every store is equal.
    pub fn first_store_difference(&self, other: &Self) -> Option<IndexMismatch> {
        if self.state != other.state {
            return Some(IndexMismatch::Counts);
        }
        if let (Some(a), Some(b)) = (&self.admitted, &other.admitted) {
            if !a.same_memory(b) {
                return Some(IndexMismatch::Memory);
            }
        }
        (self.terms != other.terms).then_some(IndexMismatch::Terms)
    }
}
