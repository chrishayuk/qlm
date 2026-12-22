//! The common addressing contract (graph-native convergence, `docs/stocktake/03` §3).
//!
//! Every way of choosing nodes is an [`Address`] implementation: given the graph and a querying node,
//! it returns scored nodes. The scoring differs (statistical lift, exact identity, relations, bilinear
//! relevance over dense node features (`crate::dense_address`), and, outside this crate, the block's
//! attention and capability proposals); the contract and the shared
//! normalisation ([`normalise`]) do not.
//!
//! Scores are unnormalised and sorted by score (highest first), equal scores by node id, so every
//! implementation is deterministic. Normalising is a separate, shared step.

use crate::basics::{NodeId, TypeId};
use crate::policies::ReadAddress;
use crate::{Graph, LiftTable};
use qlm_alu::Value as Exact;

/// A successful query may have no matches. A refused query preserves its typed error.
pub trait Address<E = crate::StateError> {
    /// Scores nodes for the query node `from`, highest first, ties by node id.
    fn address(&self, g: &mut Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, E>;
}

/// Statistical addressing: `from`'s q-features meet earlier nodes' k-features through a lift table
/// (exactly [`Graph::address`] when `from` is the current position).
pub struct Lift<'a> {
    pub q: TypeId,
    pub k: TypeId,
    pub table: &'a LiftTable,
}

impl Address for Lift<'_> {
    fn address(
        &self,
        g: &mut Graph,
        from: NodeId,
    ) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
        checked_scores(g.address_from(from, self.q, self.k, self.table))
    }
}

/// Exact identity: every other node whose attribute `k` equals `from`'s attribute `q` (score 1).
pub struct Same {
    pub q: TypeId,
    pub k: TypeId,
}

impl Address for Same {
    fn address(
        &self,
        g: &mut Graph,
        from: NodeId,
    ) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
        let Some(v) = g.attr(from, self.q).cloned() else {
            return Ok(Vec::new());
        };
        Ok(g.with_attr(self.k, &v)
            .into_iter()
            .filter(|&n| n != from)
            .map(|n| (n, 1.0))
            .collect())
    }
}

/// Exact value: every node whose attribute `k` equals `value` (score 1); `from` is not used.
pub struct HasValue {
    pub k: TypeId,
    pub value: Exact,
}

impl Address for HasValue {
    fn address(
        &self,
        g: &mut Graph,
        _from: NodeId,
    ) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
        Ok(g.with_attr(self.k, &self.value)
            .into_iter()
            .map(|n| (n, 1.0))
            .collect())
    }
}

/// A relation, forwards: the targets of `from`'s `rel` edges, scored by edge weight.
pub struct Follow {
    pub rel: TypeId,
}

impl Address for Follow {
    fn address(
        &self,
        g: &mut Graph,
        from: NodeId,
    ) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
        checked_scores(sorted(
            g.edges(from, self.rel)
                .into_iter()
                .map(|e| (e.dst, e.weight))
                .collect(),
        ))
    }
}

/// A relation, backwards: the sources of `rel` edges into `from` (score 1).
pub struct Back {
    pub rel: TypeId,
}

impl Address for Back {
    fn address(
        &self,
        g: &mut Graph,
        from: NodeId,
    ) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
        self.scores(g, from)
    }
}

impl ReadAddress for Back {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
        checked_scores(sorted(
            g.incoming(from, self.rel)
                .into_iter()
                .map(|n| (n, 1.0))
                .collect(),
        ))
    }
}

pub(crate) fn checked_scores(
    scores: Vec<(NodeId, f64)>,
) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
    if scores.iter().any(|(_, s)| !s.is_finite()) {
        return Err(crate::StateError::Weight);
    }
    Ok(scores)
}

/// Merges repeated nodes (scores summed in order) and sorts: highest first, ties by id.
pub fn sorted(xs: Vec<(NodeId, f64)>) -> Vec<(NodeId, f64)> {
    let mut m: indexmap::IndexMap<NodeId, f64> = indexmap::IndexMap::new();
    for (n, s) in xs {
        *m.entry(n).or_insert(0.0) += s;
    }
    let mut out: Vec<(NodeId, f64)> = m.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

/// How scores become read weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Norm {
    /// Unchanged.
    Raw,
    /// Divided by their sum (positive scores only; others dropped).
    Sum,
    /// exp(score / temperature), normalised (temperature > 0).
    Softmax { temperature: f64 },
    /// The k highest, unchanged.
    TopK(usize),
}

/// Applies a normalisation to scored nodes (in the order given). A score that is not finite (NaN, ±inf) is
/// refused under every normalisation: it has no place in an order or a weight.
pub fn normalise(xs: &[(NodeId, f64)], norm: Norm) -> Result<Vec<(NodeId, f64)>, String> {
    if let Some(&(n, s)) = xs.iter().find(|x| !x.1.is_finite()) {
        return Err(format!("node {n} has a score {s} that is not finite"));
    }
    Ok(match norm {
        Norm::Raw => xs.to_vec(),
        Norm::TopK(k) => xs.iter().take(k).copied().collect(),
        Norm::Sum => {
            let pos: Vec<(NodeId, f64)> = xs.iter().copied().filter(|x| x.1 > 0.0).collect();
            let z: f64 = pos.iter().map(|x| x.1).sum();
            if z > 0.0 {
                pos.into_iter().map(|(n, s)| (n, s / z)).collect()
            } else {
                Vec::new()
            }
        }
        Norm::Softmax { temperature } => {
            if !(temperature > 0.0 && temperature.is_finite()) {
                return Err(format!(
                    "softmax temperature {temperature} is not positive and finite"
                ));
            }
            let scores: Vec<f64> = xs.iter().map(|x| x.1).collect();
            if scores.iter().any(|x| x.is_nan()) {
                return Err("a softmax score is NaN".into());
            }
            // no mass to share (every score −∞, or one +∞): nothing is addressed
            let Some(w) =
                crate::linalg::softmax(&scores, temperature, crate::linalg::Total::InOrder)
            else {
                return Ok(Vec::new());
            };
            xs.iter().zip(w).map(|(x, w)| (x.0, w)).collect()
        }
    })
}
