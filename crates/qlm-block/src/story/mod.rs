//! **Story execution.** The block is sentence-level: each sentence starts afresh at START. A story
//! runs sentence by sentence above it ([`StorySession`]).
//!
//! - **Tokens.** Words 0..V and END = V. END closes a sentence.
//! - **One record of the story.** The Token and Sentence nodes of its graph, in order, are the story. The session keeps
//!   no words or counts beside them.
//! - **Bounds.** A story takes at most `max_tokens` tokens ([`StoryLimits`], caller-supplied, no default); one past it
//!   is refused, not cut off.

mod features;
mod limits;
mod session;

pub use features::{story_features, FeatureRow};
pub use limits::{StoryError, StoryLimits};
pub use session::{StorySession, UNTRACKED};
