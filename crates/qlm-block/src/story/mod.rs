//! **Story execution.** The block is sentence-level: each sentence starts afresh at START. A story
//! runs sentence by sentence above it ([`StorySession`]), with its counts in a [`StoryState`].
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

mod admission;
mod features;
mod session;
mod state;

pub use admission::StoryAdmission;
pub use features::{story_features, FeatureRow};
pub use session::{index_names, IndexMismatch, StorySession, UNTRACKED};
pub use state::{StoryError, StoryLimits, StoryState};
