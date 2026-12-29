//! The working graph's basic types.

/// A token id. The end-of-sentence token is `vocab_size` (one past the last word).
pub type Token = i64;

/// An index of a node in a working graph (one node per token occurrence).
pub type NodeId = usize;

/// An interned relation, attribute or dense type name.
pub type TypeId = u16;
