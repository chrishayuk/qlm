use crate::cycle::selection::SelectionError;
use crate::state::StateError;

#[derive(Debug, Clone, PartialEq)]
pub enum ReadError {
    TokenLimit,
    InvalidSelectionWeight,
    WitnessLimit {
        limit: usize,
    },
    Write(crate::cycle::WriteRefusal),
    UnboundSurface,
    /// An occurrence's identity edge is malformed.
    Identity(crate::lexical::Unresolved),
    Graph(StateError),
    /// The capability gave no admissible decision.
    Program(super::program::Refusal),
    Selection(SelectionError),
    Invalid(&'static str),
    Composition(String),
}
impl From<&'static str> for ReadError {
    fn from(reason: &'static str) -> Self {
        Self::Invalid(reason)
    }
}
impl From<String> for ReadError {
    fn from(reason: String) -> Self {
        Self::Composition(reason)
    }
}
impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "occurrence read: {self:?}")
    }
}
impl std::error::Error for ReadError {}
/// For the operators and loaders whose refusals are plain text.
impl From<ReadError> for String {
    fn from(reason: ReadError) -> Self {
        reason.to_string()
    }
}
