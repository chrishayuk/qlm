//! **Route.** Which earlier nodes a position reads, and with what weight: a list of read
//! slots with explicit node identities.
//!
//! Routing rules are engine primitives; *which* relevance to rank by, and how to learn it,
//! is the research layer's choice (passed in a [`Policy`]).

use crate::address::{top_k, Relevance};

/// The node index of the START read slot (START is not a node of the sentence).
pub const START_NODE: usize = usize::MAX;

/// Node supplying the input to the next position of a prefix of length t.
pub(crate) fn current_node(t: usize) -> usize {
    t.checked_sub(1).unwrap_or(START_NODE)
}

/// The token a slot's node reads: `seq[node]`, or START (`start_tok`) for [`START_NODE`].
pub fn node_token(seq: &[usize], node: usize, start_tok: usize) -> usize {
    if node == START_NODE {
        start_tok
    } else {
        seq[node]
    }
}

/// One read slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    pub node: usize,
    pub weight: f64,
}

pub type Route = Vec<Slot>;

/// Where a position's read slots come from.
#[derive(Clone, Debug)]
pub enum Policy {
    /// The model as fitted: the top `top` nodes with s > 0, weight s / (Σ s + 1).
    Threshold,
    /// The threshold route's slot count and weights, filled in rank order by another
    /// relevance (no threshold; ties by node index). Read count, mass and coverage are the
    /// fitted model's by construction; only the nodes change.
    Matched(Relevance),
    /// Given routes, one per position.
    Explicit(Vec<Route>),
}

impl Policy {
    /// Validate all supplied rows before executing any of them. At position t,
    /// t-1 is visible, t is the prediction target and START is a separate node.
    pub fn validate_positions(&self, positions: usize) -> Result<(), String> {
        if let Self::Explicit(rows) = self {
            if rows.len() != positions {
                return Err(format!(
                    "expected one route per position ({positions}), got {}",
                    rows.len()
                ));
            }
            for (t, row) in rows.iter().enumerate() {
                validate_route(t, row)?;
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_route(t: usize, row: &Route) -> Result<(), String> {
    for s in row {
        if s.node != START_NODE && s.node >= t {
            return Err(format!(
                "route at position {t} reads node {} outside the visible prefix",
                s.node
            ));
        }
        if !s.weight.is_finite() || s.weight < 0.0 {
            return Err(format!(
                "route at position {t} requires finite non-negative weights"
            ));
        }
    }
    Ok(())
}

/// The fitting rule: the top `top` earlier nodes with s > 0, weights s / (Σ s + 1), in rank order.
pub fn threshold_route(scores: &[f64], top: usize) -> Route {
    let js = top_k(scores, top, |_, s| s > 0.0);
    let mut z = 0.0;
    for &j in &js {
        z += scores[j];
    }
    z += 1.0;
    js.into_iter()
        .map(|j| Slot {
            node: j,
            weight: scores[j] / z,
        })
        .collect()
}

/// Fill a template's slots (its count and weights, in order) with the top-ranked nodes.
pub fn matched_route(template: &Route, rank: &[f64]) -> Route {
    top_k(rank, template.len(), |_, _| true)
        .into_iter()
        .zip(template)
        .map(|(j, s)| Slot {
            node: j,
            weight: s.weight,
        })
        .collect()
}

/// Route statistics: positions with any read, reads, read mass.
pub fn stats(routes: &[Route]) -> (usize, usize, f64) {
    (
        routes.iter().filter(|r| !r.is_empty()).count(),
        routes.iter().map(Vec::len).sum(),
        routes.iter().flatten().map(|s| s.weight).sum(),
    )
}
