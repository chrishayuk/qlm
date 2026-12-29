//! The one contract for choosing nodes: given the graph and a querying node, an addresser returns scored nodes.
//!
//! Scores are not normalised. They come highest first, equal scores by node id, unless an implementation states
//! another order for ties. An addresser reads the graph and never writes it.

pub mod path;
pub mod walk;

use crate::state::NodeId;
use crate::state::{Graph, StateError};
use std::collections::BTreeMap;

/// Nodes with their scores.
pub type Scores = Vec<(NodeId, f64)>;

/// A successful query may have no matches. A refused query keeps its typed error.
pub trait Address<E = StateError> {
    /// The nodes that the query node `from` addresses, with their scores.
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, E>;
}

pub(crate) fn checked_scores(scores: Scores) -> Result<Scores, StateError> {
    if scores.iter().any(|(_, s)| !s.is_finite()) {
        return Err(StateError::Weight);
    }
    Ok(scores)
}

/// Highest score first, ties by id.
pub(crate) fn ranked(scores: Scores) -> Result<Scores, StateError> {
    let mut scores = checked_scores(scores)?;
    scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Ok(scores)
}

/// Merges repeated nodes (scores summed in order) and sorts: highest first, ties by id.
pub fn sorted(xs: Scores) -> Scores {
    let mut merged = BTreeMap::new();
    for (n, s) in xs {
        *merged.entry(n).or_insert(0.0) += s;
    }
    let mut out: Scores = merged.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}
