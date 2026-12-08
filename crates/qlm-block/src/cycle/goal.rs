//! Built-in goal tests. Neither reads a gold answer.
//!
//! - [`TypeGoal`] accepts a step whose Result has the declared node kind (and carries a declared attribute or dense
//!   type). It is the **minimal baseline**: a type match alone does not say a task is complete.
//! - [`ScoredGoal`] gives P(stop | state) = σ(bias + w · f(state)) from caller-supplied features and weights (a
//!   log-linear model, class A: fitted from counts or by a convex fit). It is the **intended route**: its
//!   log-probability enters the beam score, so stopping is learned rather than declared.

use super::types::{CycleTypes, Decision, GoalTest, Partial, Verdict};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Graph, NodeKind};

/// Accept when the step's first Result is a node of `kind` and, if `carries` is given, has that exact attribute
/// or dense row; otherwise continue. No stopping probability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeGoal {
    pub kind: NodeKind,
    pub carries: Option<TypeId>,
}

impl GoalTest for TypeGoal {
    fn test(
        &self,
        g: &Graph,
        _t: &CycleTypes,
        _goal: Option<NodeId>,
        results: &[NodeId],
        _at: &Partial,
    ) -> Decision {
        let Some(&r) = results.first() else {
            return Verdict::Continue.into();
        };
        let typed = g.kind(r) == Some(self.kind)
            && (self.carries).is_none_or(|c| g.attr(r, c).is_some() || g.dense(r, c).is_some());
        if typed {
            Verdict::Accept.into()
        } else {
            Verdict::Continue.into()
        }
    }
}

/// The features a [`ScoredGoal`] reads: of the graph, the goal node, the step's Results and the derivation.
pub type StopFeatures<'a> = &'a dyn Fn(&Graph, Option<NodeId>, &[NodeId], &Partial) -> Vec<f64>;

/// P(stop | state) = σ(bias + Σ weights[i] · features[i]); Accept when it reaches `accept_at`, else Continue. The
/// log-probability is returned as the stopping term. A feature vector of another length than `weights` gives
/// P(stop) = 0 (never stops; no stopping term).
pub struct ScoredGoal<'a> {
    pub features: StopFeatures<'a>,
    pub weights: Vec<f64>,
    pub bias: f64,
    /// The P(stop) at which a derivation is accepted, in (0, 1].
    pub accept_at: f64,
}

impl ScoredGoal<'_> {
    /// log P(stop) for these features (`None`: a length mismatch, or a non-finite score).
    pub fn stop_log_prob(&self, f: &[f64]) -> Option<f64> {
        if f.len() != self.weights.len() {
            return None;
        }
        let z = self.bias + f.iter().zip(&self.weights).map(|(x, w)| x * w).sum::<f64>();
        if !z.is_finite() {
            return None;
        }
        // log σ(z), stably on both sides
        Some(if z >= 0.0 {
            -(-z).exp().ln_1p()
        } else {
            z - z.exp().ln_1p()
        })
    }
}

impl GoalTest for ScoredGoal<'_> {
    fn test(
        &self,
        g: &Graph,
        _t: &CycleTypes,
        goal: Option<NodeId>,
        results: &[NodeId],
        at: &Partial,
    ) -> Decision {
        let f = (self.features)(g, goal, results, at);
        let Some(lp) = self.stop_log_prob(&f) else {
            return Verdict::Continue.into();
        };
        let verdict = if lp >= self.accept_at.ln() {
            Verdict::Accept
        } else {
            Verdict::Continue
        };
        Decision {
            verdict,
            stop_log_prob: Some(lp),
        }
    }
}
