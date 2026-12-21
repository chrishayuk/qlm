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

pub mod construct;
mod contract_error;
mod dense;
mod distribution;
mod driver;
mod effect;
mod error;
mod executed;
mod goal;
pub mod identity;
mod invoke;
pub(crate) use invoke::check_operand;
mod policy;
mod scoped;
mod scorer;
mod search;
pub mod selection;
mod template;
mod types;
mod writes;

pub use contract_error::{Defined, DefinitionError, GoalTestError, LimitError, TransformError};
pub use dense::{DenseMap, DenseTransform, DENSE_MAP_SEMANTICS};
pub use distribution::{
    Advance, AdvanceAt, DistributionStep, DistributionSteps, Operator, Output, Physical,
    Settlement, DISTRIBUTION_STEP_SEMANTICS,
};
pub use driver::run_cycle;
pub use effect::EffectTransform;
pub use error::{ConfigError, CycleError, GoalError, ProposalError};
pub use goal::{ScoredGoal, StopFeatures, TypeGoal};
pub use identity::{IdentityReason, IdentityRefusal, PendingRole, Resolution, DEPENDENCY};
pub use invoke::{Binding, InvokeTransform, ResultBound};
pub use policy::{DerivationPolicy, Inconsistency, PolicyError, PolicyHook, PolicyIdentity};
pub use scoped::run_cycle_scoped;
pub use scorer::{check, check_scores, score_checked, Scored, Scorer, ScorerError};
pub use search::{Cut, Dedup, OnStateRefusal, Search, SearchError, StepScore, SEARCH_SEMANTICS};
pub use selection::{Opens, ReadProposal, Scale, Selection, SelectionError};
pub use template::{step_content, template_id, TEMPLATE_SEMANTICS};
pub use types::{
    Applied, Chain, Completeness, CutBy, CycleConfig, CycleOutcome, CycleTypes, Decision,
    DenseBounds, EffectBounds, GoalTest, InvokeBounds, Kind, Partial, Proposal, Proposed, Ref,
    RefusalClass, RefusalReason, Rejection, Scope, Status, StepBounds, StepRecord, StepRefusal,
    Template, TemplateStep, Transform, Undecided, Verdict, Version,
};
pub use writes::{
    apply_operator_writes as apply_writes, join_scoped, AppliedWrites, GraphWrite, Place,
    WriteRefusal, ENTITY_WORD,
};
pub(crate) use writes::{write_occurrence_lists, write_sequence};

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
    let z = qlm_wgraph::linalg::logsumexp(xs);
    if z.is_finite() {
        xs.iter_mut().for_each(|x| *x -= z);
    }
}

/// The order ops are considered in: score descending, then index; −∞ (masked) omitted.
pub(crate) fn by_score(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len())
        .filter(|&i| scores[i] != f64::NEG_INFINITY)
        .collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order
}
