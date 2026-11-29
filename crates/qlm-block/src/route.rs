//! **Route.** Which earlier nodes a position reads, and with what weight: a list of read
//! slots with explicit node identities.
//!
//! Routing rules are engine primitives; *which* relevance to rank by, and how to learn it,
//! is the research layer's choice (passed in a [`Policy`]).

use crate::address::{top_k, Relevance};

/// The node index of the START read slot (START is not a node of the sentence).
pub const START_NODE: usize = usize::MAX;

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

/// How chosen nodes' scores become read weights (a diagnostic; the fitted model is `Damped`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Weighting {
    /// The fitting rule: the top `top` nodes with s > 0, weight s / (Σ s + 1) (total mass < 1).
    #[default]
    Damped,
    /// The same nodes, weight s / Σ s (unit mass).
    UnitSum,
    /// Softmax over the top `top` candidates of any sign, exp(s / temp) normalised (unit mass).
    Softmax { temp: f64 },
}

/// Route by a weighting rule (see [`Weighting`]); `Damped` is [`threshold_route`].
pub fn weighted_route(scores: &[f64], top: usize, w: Weighting) -> Route {
    match w {
        Weighting::Damped => threshold_route(scores, top),
        Weighting::UnitSum => {
            let r = threshold_route(scores, top);
            let z: f64 = r.iter().map(|s| scores[s.node]).sum();
            r.into_iter()
                .map(|s| Slot {
                    node: s.node,
                    weight: scores[s.node] / z,
                })
                .collect()
        }
        Weighting::Softmax { temp } => {
            let js = top_k(scores, top, |_, s| s.is_finite());
            if js.is_empty() {
                return Vec::new();
            }
            let mx = js
                .iter()
                .map(|&j| scores[j])
                .fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = js
                .iter()
                .map(|&j| ((scores[j] - mx) / temp).exp())
                .collect();
            let z: f64 = e.iter().sum();
            js.into_iter()
                .zip(e)
                .map(|(j, x)| Slot {
                    node: j,
                    weight: x / z,
                })
                .collect()
        }
    }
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
