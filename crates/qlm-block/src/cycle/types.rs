//! The cycle's vocabulary: step kinds, operand references, proposals, derivations in progress, bounds and outcomes.

use crate::effects::{self, EffectTypes};
use crate::invoke::Bindings;
use crate::quantity::graph::QuantityTypes;
use qlm_alu::Value;
use qlm_program::capability::Id;
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Graph, StateBudgets, StateError};

// The template vocabulary (step kinds, operand references, steps, templates) is data shared with acquisition
// (`qlm_synth::compose` compiles an invoke-only template): it lives in `qlm_program::template`.
pub use qlm_program::template::{Kind, Ref, Template, TemplateStep, Version};

/// A transform's proposal for the next step of one derivation.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub kind: Kind,
    pub op: Id,
    pub operands: Vec<Ref>,
    /// The log-probability among the transform's own proposals for this derivation (normalised within the kind;
    /// −∞ is not proposed).
    pub log_prob: f64,
}

/// A transform's proposals for one derivation, with the work proposing used.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposed {
    pub proposals: Vec<Proposal>,
    /// The work proposing did (candidate programs executed to test definedness: program steps). The driver
    /// charges it to the kind's work account.
    pub work: u64,
    /// The allowance the driver gave ran out before proposing finished: the proposals are incomplete and the
    /// driver stops the cycle, `Spent`.
    pub spent: bool,
}

impl Proposed {
    /// Proposals made without executing anything (no work).
    pub fn free(proposals: Vec<Proposal>) -> Proposed {
        Proposed {
            proposals,
            work: 0,
            spent: false,
        }
    }
}

/// What an applied proposal wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Applied {
    /// The step's Results, in the kind's order (an effect update: the new state nodes in role order).
    pub results: Vec<NodeId>,
    /// The Event node an effect update wrote (not an output; `None` for every other step).
    pub event: Option<NodeId>,
    /// The work the step used (program steps; for a dense map, multiply-adds). At most the allowance the
    /// driver gave.
    pub work: u64,
}

/// Why a proposal was not applied, with the work done before the refusal (the driver charges it). The driver
/// discards the step's region, so a refusal writes nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRefusal {
    pub reason: RefusalReason,
    pub work: u64,
}

impl StepRefusal {
    /// A refusal before any work was done.
    pub fn new(reason: RefusalReason) -> StepRefusal {
        StepRefusal { reason, work: 0 }
    }

    /// [`RefusalReason::Invalid`], before any work was done.
    pub fn invalid(s: &str) -> StepRefusal {
        StepRefusal::new(RefusalReason::Invalid(s.to_string()))
    }
}

/// What a [`StepRefusal`] refuses for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RefusalReason {
    Effect(effects::Refusal),
    State(StateError),
    /// Anything else the transform refuses (an unknown op id, an operand without a value, an execution refusal).
    Invalid(String),
    /// A caller's execution bound refused this application: the ALU's result or work bits for a supplied operation,
    /// the program's step bound for an acquired one. Counted apart ([`CycleOutcome::bound_refused_by_kind`]); the
    /// cycle goes on.
    Bound,
    /// The allowance the driver gave (the rest of the kind's work account) ran out: the driver stops, `Spent`.
    Spent,
}

/// The goal test's decision on a step's Results.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Verdict {
    /// A goal: the derivation stops, reached.
    Accept,
    /// Extend the derivation.
    Continue,
    /// Kept as evidence, marked rejected: never an operand later, never extended.
    Reject,
}

/// The invoke transform's per-step bounds (as [`crate::invoke::InvokeConfig`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvokeBounds {
    pub top_caps: usize,
    /// Operands of one derivation offered (refused beyond).
    pub max_operands: usize,
    /// Bindings enumerated per capability (refused beyond).
    pub max_bindings: usize,
    pub bindings: Bindings,
}

/// The effect transform's per-step bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectBounds {
    /// Effects considered per derivation, best first by their scores.
    pub top_effects: usize,
    /// Proposals (role bindings × number choices) per effect (refused beyond).
    pub max_bindings: usize,
    /// The most state versions in one entity's chain.
    pub max_versions: usize,
    pub store_bits: u64,
    /// Steps of one event's programs together.
    pub work: u64,
    /// The effect's own region inside the step's (the event and its states).
    pub region: StateBudgets,
}

/// The dense transform's per-step bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseBounds {
    /// Maps considered per derivation, best first by their scores.
    pub top_maps: usize,
    /// Operands carrying a map's input type offered (refused beyond).
    pub max_operands: usize,
}

/// Every per-step bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepBounds {
    /// The region each step is applied in.
    pub region: StateBudgets,
    pub invoke: InvokeBounds,
    pub effect: EffectBounds,
    pub dense: DenseBounds,
}

/// Where the beam cuts at each depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// At most `beam` proposals are applied, best first; every continued child extends.
    Applied,
    /// Every proposal is applied, in enumeration order; the best `beam` continued children (by their score) are the
    /// parents the next depth extends.
    Parents,
}

/// When a step is scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepScore {
    /// At proposal: each transform's log-probability, plus its kind's prior, renormalised over the union of a
    /// derivation's proposals; a derivation's score is the sum over its steps.
    Proposal,
    /// After execution: the transform scores the children applied at a depth, all at once
    /// ([`Transform::score_applied`]), and a child's score is that raw score. Needs exactly one transform.
    Executed,
}

/// Which applied derivations are kept apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dedup {
    /// Candidates with one template id: the first in order is kept.
    Template,
    /// Every candidate is kept.
    None,
}

/// How the one driver searches: declared policy data, so families that search differently share the driver
/// ("unification does not mean uniformity"; T1.2c).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Search {
    pub cut: Cut,
    pub score: StepScore,
    pub dedup: Dedup,
}

impl Search {
    /// Proposals scored and beamed before application, deduplicated by template: the cycle's search since it was
    /// built (invocation, effects, dense maps, the step chain).
    pub const PROPOSAL: Search = Search {
        cut: Cut::Applied,
        score: StepScore::Proposal,
        dedup: Dedup::Template,
    };
    /// Every proposal applied, scored after execution, the best `beam` extended, nothing deduplicated: the numeric
    /// read's derivations.
    pub const EXHAUSTIVE: Search = Search {
        cut: Cut::Parents,
        score: StepScore::Executed,
        dedup: Dedup::None,
    };
}

/// The cycle's bounds. Every one is the caller's; per-kind arrays are indexed by [`Kind::index`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CycleConfig {
    /// How it searches.
    pub search: Search,
    /// Steps in one derivation.
    pub max_steps: usize,
    /// Steps applied per depth (refused applications do not count).
    pub beam: usize,
    /// Independent branches (steps reading only inputs and constants) per derivation; at least 1.
    pub max_branches: usize,
    /// Nodes of rejected steps kept in the graph (as evidence): every node of the step's region (Results, an
    /// Event, state versions), all marked rejected. Beyond it a rejected step's region is discarded and only its
    /// [`Rejection`] record is kept. A Continue at the last depth (`max_steps`) is stored the same way.
    pub max_rejected_nodes: usize,
    /// Applications attempted per kind (refused ones included).
    pub max_expansions: [u64; 3],
    /// Work per kind: every execution the kind does, proposing (definedness tests) and applying, refused
    /// applications included. Each execution is capped at what is left, so the bound limits the work done.
    pub max_work: [u64; 3],
    /// Added to a kind's log-probabilities before renormalising over the union (−∞ disables the kind). Data: a
    /// fitted class-A prior (counts), or 0 for none.
    pub kind_log_prior: [f64; 3],
    pub step: StepBounds,
}

/// The relation and attribute types the cycle uses, interned once per graph.
#[derive(Clone, Debug)]
pub struct CycleTypes {
    pub quantity: QuantityTypes,
    pub effect: EffectTypes,
    /// [`super::REJECTED`]: marks a rejected Result.
    pub rejected: TypeId,
}

impl CycleTypes {
    /// The types, with role relations for effects of up to `max_roles` roles.
    pub fn intern(g: &mut Graph, max_roles: usize) -> CycleTypes {
        CycleTypes {
            quantity: QuantityTypes::intern(g),
            effect: EffectTypes::intern(g, max_roles),
            rejected: g.types.id(super::REJECTED),
        }
    }
}

/// One applied step of a derivation.
#[derive(Clone, Debug, PartialEq)]
pub struct StepRecord {
    pub step: TemplateStep,
    pub results: Vec<NodeId>,
    /// The within-kind log-probability.
    pub raw: f64,
    /// After the kind prior and renormalising over the union of the step's proposals.
    pub combined: f64,
    /// The step's content id ([`super::template`]).
    pub content: Id,
    /// The Event node an effect update wrote (`None` for every other step).
    pub event: Option<NodeId>,
    /// The goal test's log P(stop) after this step, if it gave one.
    pub stop_log_prob: Option<f64>,
}

/// A derivation in progress: the cycle's inputs and constants, each input entity's initial state node, and the
/// steps applied so far.
#[derive(Clone, Debug, PartialEq)]
pub struct Partial {
    pub inputs: Vec<NodeId>,
    pub constants: Vec<NodeId>,
    /// Per input: its current state node when the cycle started (`None`: not an entity, or no state).
    pub initial: Vec<Option<NodeId>>,
    pub steps: Vec<StepRecord>,
    /// Σ of the steps' combined scores, plus each stopping term (see [`GoalTest`]).
    pub log_score: f64,
}

impl Partial {
    pub fn depth(&self) -> usize {
        self.steps.len()
    }

    /// Independent branches: steps that read no earlier step of the derivation (inputs and constants only).
    pub fn branches(&self) -> usize {
        (self.steps.iter())
            .filter(|s| s.step.operands.iter().all(|r| r.step().is_none()))
            .count()
    }

    /// Whether every step but the last has an output a later step reads: no dead branch. Only a connected
    /// derivation is accepted.
    pub fn is_connected(&self) -> bool {
        let n = self.steps.len();
        let mut read = vec![false; n];
        for s in &self.steps {
            for j in s.step.operands.iter().filter_map(Ref::step) {
                if j < n {
                    read[j] = true;
                }
            }
        }
        read.iter().take(n.saturating_sub(1)).all(|&r| r)
    }

    /// The node a reference denotes in this derivation (for a state, the version's state node; `None` if there is
    /// none or the reference is out of range).
    pub fn node(&self, r: &Ref) -> Option<NodeId> {
        match *r {
            Ref::Input(k) => self.inputs.get(k).copied(),
            Ref::Constant(c) => self.constants.get(c).copied(),
            Ref::Step { step, output } => self.steps.get(step)?.results.get(output).copied(),
            Ref::State { entity, version } => self.version_node(entity, version)?,
        }
    }

    /// The state node of input `entity` at `version` (`Some(None)`: no state; `None`: out of range).
    pub fn version_node(&self, entity: usize, version: Version) -> Option<Option<NodeId>> {
        match version {
            Version::Initial => self.initial.get(entity).copied(),
            Version::Step { step, output } => {
                Some(Some(*self.steps.get(step)?.results.get(output)?))
            }
        }
    }

    /// The derivation's own Results with their references, in step order.
    pub fn results(&self) -> Vec<(Ref, NodeId)> {
        let mut out = Vec::new();
        for (step, s) in self.steps.iter().enumerate() {
            for (output, &n) in s.results.iter().enumerate() {
                out.push((Ref::Step { step, output }, n));
            }
        }
        out
    }

    /// The version of input `entity`'s state this derivation reads now: the last state of it a step wrote, else
    /// the initial one.
    pub fn current_version(&self, g: &Graph, t: &EffectTypes, entity: usize) -> Version {
        let Some(&e) = self.inputs.get(entity) else {
            return Version::Initial;
        };
        for (step, s) in self.steps.iter().enumerate().rev() {
            for (output, &n) in s.results.iter().enumerate() {
                if g.edges(n, t.state_of).iter().any(|x| x.dst == e) {
                    return Version::Step { step, output };
                }
            }
        }
        Version::Initial
    }

    /// The exact value a reference's node carries (`value` attribute), if any.
    pub fn value<'g>(&self, g: &'g Graph, t: &QuantityTypes, r: &Ref) -> Option<&'g Value> {
        g.attr(self.node(r)?, t.value)
    }
}

/// A finished or unfinished derivation, as reported.
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    pub template: Template,
    /// [`super::template_id`] of the template.
    pub template_id: Id,
    /// Per step, its Result nodes.
    pub results: Vec<Vec<NodeId>>,
    /// Per step, the Event node an effect update wrote (`None` for every other step).
    pub events: Vec<Option<NodeId>>,
    /// Per step: (raw within-kind log-probability, combined log-probability).
    pub step_log_scores: Vec<(f64, f64)>,
    /// Per step: the goal test's log P(stop), if it gave one.
    pub stop_log_probs: Vec<Option<f64>>,
    /// Σ of the combined scores and the stopping terms.
    pub log_score: f64,
    /// The goal test's verdict on the last step (Accept or Continue; rejections are [`Rejection`]s).
    pub verdict: Verdict,
}

/// The scoped route ([`super::run_cycle_scoped`]): the whole cycle runs inside one outer region, and only the
/// best `keep` accepted chains are committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    /// The outer region's budgets (every step's region commits into it).
    pub region: StateBudgets,
    /// How many accepted chains to keep, best first (0 keeps nothing).
    pub keep: usize,
}

/// The compact record every rejection keeps, whether or not its Results are still stored.
#[derive(Clone, Debug, PartialEq)]
pub struct Rejection {
    /// The derivation's template, the rejected step included.
    pub template: Template,
    pub template_id: Id,
    /// The rejected step's index in its derivation.
    pub step: usize,
    pub kind: Kind,
    pub op: Id,
    /// Reject, or Continue for a step at the last depth (it can never be extended, so it is not kept as a chain).
    pub verdict: Verdict,
    /// The rejected step's (raw within-kind, combined) log-probability.
    pub step_log_score: (f64, f64),
    /// The derivation's score with the rejected step.
    pub log_score: f64,
    /// Its Result nodes, marked rejected, when stored within `max_rejected_nodes`; `None` when not stored (or
    /// released by the scoped route).
    pub results: Option<Vec<NodeId>>,
}

/// Why the cycle stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// A derivation was accepted (the depth it was found at was completed).
    Reached,
    /// No derivation left to extend, or `max_steps` reached, without an accepted one.
    Exhausted,
    /// An expansion or work account reached its bound; the cycle stopped there.
    Spent,
    /// The caller cancelled; the cycle stopped before the next application.
    Cancelled,
    /// The graph's state budget (or the scoped route's outer region) refused to commit an accepted or continued
    /// step: the step was discarded and the cycle stopped there, so no accept is ever dropped silently.
    Full,
}

/// What a cycle did.
#[derive(Clone, Debug, PartialEq)]
pub struct CycleOutcome {
    pub status: Status,
    /// Every derivation applied and not rejected: accepted first, then continued; within each, by log-score
    /// (highest first), then template id. The scoped route reports only the chains it kept.
    pub chains: Vec<Chain>,
    /// Every rejection, in the order it happened.
    pub rejected: Vec<Rejection>,
    pub expansions_by_kind: [u64; 3],
    /// Work charged per kind: proposing and applying, refusals included (see [`CycleConfig::max_work`]).
    pub work_by_kind: [u64; 3],
    /// Applications refused (their regions discarded), per kind.
    pub refused_by_kind: [u64; 3],
    /// Of those, the applications a caller's execution bound refused ([`RefusalReason::Bound`]), per kind.
    pub bound_refused_by_kind: [u64; 3],
}

/// One step kind. The driver ([`super::run_cycle`]) owns the beam, budgets, regions, templates, goal tests,
/// deduplication and determinism; a transform proposes and applies.
pub trait Transform {
    fn kind(&self) -> Kind;
    /// The proposals for the next step of `at`, log-probabilities normalised among them, and the work proposing
    /// used, at most `allowance` (the rest of the kind's work account): when it runs out, stop and report it
    /// spent. Re-addresses the current graph: inputs, constants and `at`'s own Results. An error stops the cycle
    /// (a bound exceeded, a malformed scorer).
    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        b: &StepBounds,
        allowance: u64,
    ) -> Result<Proposed, String>;
    /// Applies `p` to `at`, writing its Results into the graph (inside the region the driver opened), using at
    /// most `allowance` work (refused [`RefusalReason::Spent`] when it runs out).
    fn apply(
        &self,
        g: &mut Graph,
        t: &CycleTypes,
        at: &Partial,
        p: &Proposal,
        b: &StepBounds,
        allowance: u64,
    ) -> Result<Applied, StepRefusal>;
    /// Under [`StepScore::Executed`]: one raw score per child applied at this depth (in application order), each
    /// child's last step being this transform's (log-linear: P ∝ exp(score)). A transform that scores at proposal
    /// refuses.
    fn score_applied(
        &self,
        _g: &Graph,
        _t: &CycleTypes,
        _children: &[&Partial],
    ) -> Result<Vec<f64>, String> {
        Err(format!(
            "a {} transform scores at proposal, not after execution",
            self.kind().name()
        ))
    }
}

/// Scores the derivations a depth applied, after their execution: the hook of [`StepScore::Executed`] (the numeric
/// read's derivation policy). Stateful: it is called once per depth, in order.
pub trait AppliedScorer {
    fn score(
        &mut self,
        g: &Graph,
        t: &CycleTypes,
        children: &[&Partial],
    ) -> Result<Vec<f64>, String>;
}

/// A goal test's decision, with an optional stopping log-probability.
///
/// `stop_log_prob` = log P(stop | state) enters the beam score: an accepted derivation adds it, a continued one adds
/// log(1 − P(stop)), so a learned or state-based stopping criterion ranks derivations. `None` adds nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub verdict: Verdict,
    pub stop_log_prob: Option<f64>,
}

impl From<Verdict> for Decision {
    fn from(verdict: Verdict) -> Decision {
        Decision {
            verdict,
            stop_log_prob: None,
        }
    }
}

/// The caller's goal test on a step's Results, `at` being the derivation including that step, `goal` the goal node
/// the caller gave (if any) and the graph the task's context. **At inference it never reads a gold answer.**
/// [`super::TypeGoal`] (declared type only) is the minimal baseline; [`super::ScoredGoal`] (P(stop) from features
/// and weights, class A) is the intended route. A test comparing values with a known answer is an ORACLE: an
/// evaluation control only. An Accept on a derivation with a dead branch is taken as Continue.
///
/// An error (a malformed test: a feature vector of the wrong length, a bad threshold, a caller's exception) stops
/// the cycle with `Err`.
pub trait GoalTest {
    fn test(
        &self,
        g: &Graph,
        t: &CycleTypes,
        goal: Option<NodeId>,
        results: &[NodeId],
        at: &Partial,
    ) -> Result<Decision, String>;
}

impl<F> GoalTest for F
where
    F: Fn(&Graph, &CycleTypes, &[NodeId], &Partial) -> Verdict,
{
    fn test(
        &self,
        g: &Graph,
        t: &CycleTypes,
        _goal: Option<NodeId>,
        results: &[NodeId],
        at: &Partial,
    ) -> Result<Decision, String> {
        Ok(self(g, t, results, at).into())
    }
}

/// A research-supplied scorer: one log-score per op the transform offers (capability, effect or map), for the
/// derivation `at` on the current graph. A learned scorer is class A (fitted from counts or by a convex fit).
pub type Scorer<'a> = &'a dyn Fn(&Graph, &Partial) -> Result<Vec<f64>, String>;
