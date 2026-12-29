//! What bounds a story, and what it refuses.

use std::fmt;

/// Caller-supplied bounds of one story (no defaults: the caller states its limits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoryLimits {
    /// Tokens (END included) a story may hold before a session refuses more.
    pub max_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoryError {
    /// A token outside words 0..V and END = V.
    Token { tok: usize, end: usize },
    /// The story already holds `max_tokens` tokens.
    Full { max_tokens: usize },
    /// The working graph the story writes its tokens into refused a write (a budget, an open
    /// region), or the request needs a graph of the story's own ([`crate::StorySession::reset`]
    /// on a document's graph).
    Graph(String),
    /// A request this model or policy cannot serve over a story.
    Unsupported(&'static str),
}

impl fmt::Display for StoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoryError::Token { tok, end } => {
                write!(f, "token {tok} out of range (words 0..{end}, END {end})")
            }
            StoryError::Full { max_tokens } => {
                write!(f, "the story holds its limit of {max_tokens} tokens")
            }
            StoryError::Graph(e) => write!(f, "the working graph refused the token: {e}"),
            StoryError::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for StoryError {}
