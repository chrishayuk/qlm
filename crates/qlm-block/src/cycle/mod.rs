//! **The bounded cycle driver** (engine requirement R11c; review compromise 2): ONE cycle, address → read →
//! transform → write → re-address, common to acquired capabilities, semantic effects and statistical (dense)
//! transformations. The contract is `docs/architecture/cycle.md`.
//!
//! - A [`Transform`] is one step kind: [`InvokeTransform`] (a capability called on bound operands, the logic of
//!   [`crate::invoke::invoke_step`]), [`EffectTransform`] ([`crate::effects`]: an event writes new state versions,
//!   or a query writes a Result) and [`DenseTransform`] (a content-addressed [`qlm_wgraph::Matrix`] map from one
//!   dense type to another, written as a NEW node). A transform proposes (log-probabilities normalised within its
//!   kind) and applies.
//! - The driver, [`run_cycle`], owns everything else: the beam, the budgets (expansions and work per kind,
//!   cancellation), one region per step (a refusal discards it), the templates and their content ids, the
//!   caller's goal test ([`GoalTest`]), deduplication by template id, and deterministic ties.
//!
//! **Derivations are trees.** A step reads the cycle's inputs, its constants and its own derivation's Results
//! (another derivation's are never its operands). It may start an independent branch (inputs and constants only,
//! at most `max_branches` per derivation) and a later step may join branches (`f(g(x), h(y))`); an accepted
//! derivation is connected: every step's output is read by a later step, or is the final result.
//!
//! **Goal tests never read a gold answer at inference.** [`TypeGoal`] (declared type) is the minimal baseline;
//! [`ScoredGoal`] (a learned P(stop | state) that enters the beam score) is the intended route. A test that compares
//! a value with a known answer is an oracle: an evaluation control only, never part of inference.

mod dense;
mod distribution;
mod driver;
mod effect;
mod executed;
mod goal;
mod invoke;
mod policy;
mod scoped;
mod search;
pub mod selection;
mod template;
mod types;
mod writes;

pub use dense::{DenseMap, DenseTransform, DENSE_MAP_SEMANTICS};
pub use distribution::{
    Advance, AdvanceAt, DistributionStep, DistributionSteps, Operator, Output, Physical,
    Settlement, DISTRIBUTION_STEP_SEMANTICS,
};
pub use driver::run_cycle;
pub use effect::EffectTransform;
pub use goal::{ScoredGoal, StopFeatures, TypeGoal};
pub use invoke::{Binding, InvokeTransform, ResultBound};
pub use policy::{DerivationPolicy, PolicyHook, PolicyIdentity};
pub use scoped::run_cycle_scoped;
pub use search::{
    AppliedScorer, Cut, Dedup, OnStateRefusal, Search, SearchError, StepScore, SEARCH_SEMANTICS,
};
pub use selection::{Opens, ReadProposal, Scale, Selection, SelectionError};
pub use template::{step_content, template_id, TEMPLATE_SEMANTICS};
pub use types::{
    Applied, Chain, CycleConfig, CycleOutcome, CycleTypes, Decision, DenseBounds, EffectBounds,
    GoalTest, InvokeBounds, Kind, Partial, Proposal, Proposed, Ref, RefusalReason, Rejection,
    Scope, Scorer, Status, StepBounds, StepRecord, StepRefusal, Template, TemplateStep, Transform,
    Verdict, Version,
};
pub use writes::{
    apply_writes, entity, AppliedWrites, GraphWrite, Place, WriteRefusal, ENTITY_WORD,
};

use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

/// The attribute (value `true`) that marks a Result the goal test rejected. A rejected Result stays in the graph
/// as evidence; it is never an operand later ([`crate::invoke::operands`] skips it too).
pub const REJECTED: &str = "rejected";

/// Whether node `n` is marked rejected (reads only: a graph that never rejected a Result has none).
pub fn is_rejected(g: &Graph, n: NodeId) -> bool {
    (g.types.get(REJECTED)).is_some_and(|r| g.attr(n, r) == Some(&Value::Bool(true)))
}

/// Normalises log-scores in place to log-probabilities (−∞ stays −∞; all −∞ stays all −∞).
pub(crate) fn normalise(xs: &mut [f64]) {
    let z = crate::invoke::enumerate::logsumexp(xs);
    if z.is_finite() {
        xs.iter_mut().for_each(|x| *x -= z);
    }
}

/// Checks a scorer's output: one score per op, none NaN or +∞.
pub(crate) fn check_scores(scores: &[f64], ops: usize, what: &str) -> Result<(), String> {
    if scores.len() != ops {
        return Err(format!("{} scores for {ops} {what}", scores.len()));
    }
    if scores.iter().any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err(format!("a {what} score is NaN or +inf"));
    }
    Ok(())
}

/// The order ops are considered in: score descending, then index; −∞ (masked) omitted.
pub(crate) fn by_score(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len())
        .filter(|&i| scores[i] != f64::NEG_INFINITY)
        .collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order
}
