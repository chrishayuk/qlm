//! Refusals by kind. The text stays stable for reports. Callers branch on the variant.
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The caller's cancellation predicate returned true.
    Cancelled,
    /// A declared input, story, prefix or output bound was exceeded.
    Budget(&'static str),
    /// The request does not apply to this revision.
    Request(&'static str),
    /// The named parent is no longer the live head.
    Stale,
    /// The revision declares another lexical definition.
    Unsupported { expected: &'static str },
    /// The pinned revision violates the lexical schema or its replay.
    Rejected(String),
    /// Core, Learn or the file system refused.
    Storage(String),
    /// A caller-supplied description from a consuming layer.
    Other(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("cancelled"),
            Self::Budget(s) | Self::Request(s) => f.write_str(s),
            Self::Stale => f.write_str("stale parent"),
            Self::Unsupported { expected } => {
                write!(f, "unsupported lexical format, expected {expected}")
            }
            Self::Rejected(s) | Self::Storage(s) | Self::Other(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for Error {}
impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Self::Other(s.to_owned())
    }
}
impl From<String> for Error {
    fn from(s: String) -> Self {
        Self::Other(s)
    }
}
impl From<Error> for String {
    fn from(e: Error) -> Self {
        e.to_string()
    }
}
pub(crate) fn storage(e: impl fmt::Debug) -> Error {
    Error::Storage(format!("{e:?}"))
}
pub(crate) fn rejected(s: impl Into<String>) -> Error {
    Error::Rejected(s.into())
}
