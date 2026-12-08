//! The cycle's vocabulary: step kinds, operand references, proposals, derivations in progress, bounds and outcomes.

use crate::effects::{self, EffectTypes};
use crate::invoke::Bindings;
use crate::quantity::graph::QuantityTypes;
use qlm_alu::Value;
use qlm_program::capability::Id;
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Graph, StateBudgets, StateError};

/// The kind of a step, in the fixed order ties break by: Invoke < Effect < Dense.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// An acquired capability called on bound operands ([`super::InvokeTransform`]).
    Invoke,
    /// A semantic effect applied to entities' state ([`super::EffectTransform`]).
    Effect,
    /// A statistical (dense) map from one dense type to another ([`super::DenseTransform`]).
    Dense,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Invoke, Kind::Effect, Kind::Dense];
    /// The kind's index into per-kind arrays (`[invoke, effect, dense]`).
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Invoke => "invoke",
            Kind::Effect => "effect",
            Kind::Dense => "dense",
        }
    }
}

/// Which version of an entity's state a step read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Version {
    /// The entity's current state when the cycle started (possibly none).
    Initial,
    /// The state node written as output `output` of step `step` of the same derivation.
    Step { step: usize, output: usize },
}

/// An operand of a step, relative to its derivation. Templates are written in these, so a template replays on
/// fresh inputs and constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ref {
    /// The cycle's `k`-th input node.
    Input(usize),
    /// The cycle's `c`-th constant node.
    Constant(usize),
    /// Output `output` of step `step` of the same derivation, in the step kind's declared output order (Invoke and
    /// Dense: one output, 0; Effect: an update's new state nodes in role order, `Keep` roles omitted, or a query's
    /// one Result).
    Step { step: usize, output: usize },
    /// The state of the entity that is input `entity`, at `version`.
    State { entity: usize, version: Version },
}

impl Ref {
    /// The earlier step of the same derivation the reference reads, if any.
    pub fn step(&self) -> Option<usize> {
        match *self {
            Ref::Step { step, .. }
            | Ref::State {
                version: Version::Step { step, .. },
                ..
            } => Some(step),
            _ => None,
        }
    }

    /// Whether the reference reads a Result of its own derivation (a step's result, or a state version a step
    /// wrote).
    pub fn is_own_result(&self) -> bool {
        matches!(
            self,
            Ref::Step { .. }
                | Ref::State {
                    version: Version::Step { .. },
                    ..
                }
        )
    }
}

/// One step of a template: what was applied, to what.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TemplateStep {
    pub kind: Kind,
    /// The capability's, effect's or dense map's content id.
    pub op: Id,
    pub operands: Vec<Ref>,
}

/// A derivation's steps, in the order applied. Its identity is [`super::template_id`] (order-free).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Template {
    pub steps: Vec<TemplateStep>,
}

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

/// What an applied proposal wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Applied {
    /// The step's Results, in the kind's order (an effect update: the new state nodes in role order).
    pub results: Vec<NodeId>,
    /// The work the step used (program steps; for a dense map, multiply-adds).
    pub work: u64,
}

/// Why a proposal was not applied. The driver discards the step's region, so a refusal writes nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepRefusal {
    Effect(effects::Refusal),
    State(StateError),
    /// Anything else the transform refuses (an unknown op id, an operand without a value, an execution refusal).
    Invalid(String),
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

/// The cycle's bounds. Every one is the caller's; per-kind arrays are indexed by [`Kind::index`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CycleConfig {
    /// Steps in one derivation.
    pub max_steps: usize,
    /// Steps applied per depth (refused applications do not count).
    pub beam: usize,
    /// Independent branches (steps reading only inputs and constants) per derivation; at least 1.
    pub max_branches: usize,
    /// Result nodes of rejected steps kept in the graph (as evidence); beyond it a rejected step's region is
    /// discarded and only its [`Rejection`] record is kept.
    pub max_rejected_nodes: usize,
    /// Applications attempted per kind (refused ones included).
    pub max_expansions: [u64; 3],
    /// Work per kind.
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
    /// Per step: (raw within-kind log-probability, combined log-probability).
    pub step_log_scores: Vec<(f64, f64)>,
    /// Per step: the goal test's log P(stop), if it gave one.
    pub stop_log_probs: Vec<Option<f64>>,
    /// Σ of the combined scores and the stopping terms.
    pub log_score: f64,
    /// The goal test's verdict on the last step (Accept or Continue; rejections are [`Rejection`]s).
    pub verdict: Verdict,
}

/// The compact record every rejection keeps, whether or not its Results are still stored.
#[derive(Clone, Debug, PartialEq)]
pub struct Rejection {
    pub template_id: Id,
    /// The rejected step's index in its derivation.
    pub step: usize,
    pub kind: Kind,
    pub op: Id,
    pub verdict: Verdict,
    /// The derivation's score with the rejected step.
    pub log_score: f64,
    /// Its Result nodes, marked rejected, when stored within `max_rejected_nodes`; `None` when not stored.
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
}

/// What a cycle did.
#[derive(Clone, Debug, PartialEq)]
pub struct CycleOutcome {
    pub status: Status,
    /// Every derivation applied and not rejected: accepted first, then continued; within each, by log-score
    /// (highest first), then template id.
    pub chains: Vec<Chain>,
    /// Every rejection, in the order it happened.
    pub rejected: Vec<Rejection>,
    pub expansions_by_kind: [u64; 3],
    pub work_by_kind: [u64; 3],
    /// Applications refused (their regions discarded), per kind.
    pub refused_by_kind: [u64; 3],
}

/// One step kind. The driver ([`super::run_cycle`]) owns the beam, budgets, regions, templates, goal tests,
/// deduplication and determinism; a transform proposes and applies.
pub trait Transform {
    fn kind(&self) -> Kind;
    /// The proposals for the next step of `at`, log-probabilities normalised among them. Re-addresses the current
    /// graph: inputs, constants and `at`'s own Results. An error stops the cycle (a bound exceeded, a malformed
    /// scorer).
    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        b: &StepBounds,
    ) -> Result<Vec<Proposal>, String>;
    /// Applies `p` to `at`, writing its Results into the graph (inside the region the driver opened).
    fn apply(
        &self,
        g: &mut Graph,
        t: &CycleTypes,
        at: &Partial,
        p: &Proposal,
        b: &StepBounds,
    ) -> Result<Applied, StepRefusal>;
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
pub trait GoalTest {
    fn test(
        &self,
        g: &Graph,
        t: &CycleTypes,
        goal: Option<NodeId>,
        results: &[NodeId],
        at: &Partial,
    ) -> Decision;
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
    ) -> Decision {
        self(g, t, results, at).into()
    }
}

/// A research-supplied scorer: one log-score per op the transform offers (capability, effect or map), for the
/// derivation `at` on the current graph. A learned scorer is class A (fitted from counts or by a convex fit).
pub type Scorer<'a> = &'a dyn Fn(&Graph, &Partial) -> Result<Vec<f64>, String>;
