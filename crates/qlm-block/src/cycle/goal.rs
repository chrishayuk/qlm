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
    ) -> Result<Decision, String> {
        let Some(&r) = results.first() else {
            return Ok(Verdict::Continue.into());
        };
        let typed = g.kind(r) == Some(self.kind)
            && (self.carries).is_none_or(|c| g.attr(r, c).is_some() || g.dense(r, c).is_some());
        Ok(if typed {
            Verdict::Accept
        } else {
            Verdict::Continue
        }
        .into())
    }
}

/// The features a [`ScoredGoal`] reads: of the graph, the goal node, the step's Results and the derivation.
pub type StopFeatures<'a> = &'a dyn Fn(&Graph, Option<NodeId>, &[NodeId], &Partial) -> Vec<f64>;

/// P(stop | state) = σ(bias + Σ weights[i] · features[i]); Accept when it reaches `accept_at`, else Continue. The
/// log-probability is returned as the stopping term. Malformed parameters (a non-finite weight or bias, `accept_at`
/// outside (0, 1]) are refused at construction ([`ScoredGoal::new`]) and again at test time (the fields are
/// public); a feature vector of another length than `weights`, or a non-finite score, is an error at test time.
pub struct ScoredGoal<'a> {
    pub features: StopFeatures<'a>,
    pub weights: Vec<f64>,
    pub bias: f64,
    /// The P(stop) at which a derivation is accepted, in (0, 1].
    pub accept_at: f64,
}

impl<'a> ScoredGoal<'a> {
    /// A checked scored goal (see [`ScoredGoal::check`]).
    pub fn new(
        features: StopFeatures<'a>,
        weights: Vec<f64>,
        bias: f64,
        accept_at: f64,
    ) -> Result<ScoredGoal<'a>, String> {
        let g = ScoredGoal {
            features,
            weights,
            bias,
            accept_at,
        };
        g.check()?;
        Ok(g)
    }

    /// Refuses a non-finite weight or bias, and `accept_at` outside (0, 1] (0 would accept everything; NaN would
    /// accept nothing).
    pub fn check(&self) -> Result<(), String> {
        if !(self.accept_at > 0.0 && self.accept_at <= 1.0) {
            return Err(format!("accept_at {} is not in (0, 1]", self.accept_at));
        }
        if !self.bias.is_finite() || self.weights.iter().any(|w| !w.is_finite()) {
            return Err("a stopping weight or bias that is not finite".into());
        }
        Ok(())
    }

    /// log P(stop) for these features (refused: a length mismatch, or a non-finite score).
    pub fn stop_log_prob(&self, f: &[f64]) -> Result<f64, String> {
        if f.len() != self.weights.len() {
            return Err(format!(
                "{} stopping features for {} weights",
                f.len(),
                self.weights.len()
            ));
        }
        let z = self.bias + f.iter().zip(&self.weights).map(|(x, w)| x * w).sum::<f64>();
        if !z.is_finite() {
            return Err("a stopping score that is not finite".into());
        }
        // log σ(z), stably on both sides
        Ok(if z >= 0.0 {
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
    ) -> Result<Decision, String> {
        self.check()?;
        let f = (self.features)(g, goal, results, at);
        let lp = self.stop_log_prob(&f)?;
        let verdict = if lp >= self.accept_at.ln() {
            Verdict::Accept
        } else {
            Verdict::Continue
        };
        Ok(Decision {
            verdict,
            stop_log_prob: Some(lp),
        })
    }
}
