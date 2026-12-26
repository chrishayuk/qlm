//! The cycle's vocabulary: step kinds, operand references, proposals, derivations in progress, bounds and outcomes.

use super::search::Search;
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
    /// The selected invocation offer, including its domain, contract, name
    /// and execution limits. Other transforms supply None. The template
    /// continues to identify the program by `op`.
    pub offer: Option<Id>,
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
    /// Alternatives the transform's own top-k bound (`top_caps`, `top_effects`) left unexamined: eligible ones
    /// (their score above −∞, their arity met) past the bound. A cut ([`CutBy::TopK`]); a −∞ score is a declared
    /// exclusion, not a cut.
    pub unexamined: usize,
}

impl Proposed {
    /// Proposals made without executing anything (no work).
    pub fn free(proposals: Vec<Proposal>) -> Proposed {
        Proposed {
            proposals,
            work: 0,
            spent: false,
            unexamined: 0,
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
    /// The step wrote nothing: `results` are an equivalent computation the graph already held (constitution rule 4,
    /// [`super::invoke`]), written before the step's region. The driver accepts such a step only when it wrote no
    /// node; a fresh step's results must all be in its region.
    pub reused: bool,
}

/// Why a proposal was not applied, with the work done before the refusal (the driver charges it). The driver
/// discards the step's region, so a refusal writes nothing.
#[derive(Clone, Debug, PartialEq)]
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
#[derive(Clone, Debug, PartialEq)]
pub enum RefusalReason {
    Effect(effects::Refusal),
    State(StateError),
    /// The write contract refused the Result's write list (nothing of it was written).
    Write(crate::cycle::WriteRefusal),
    /// Classed `Evaluated`, never a bound: a proposal that does not match the graph or the transform's own data (an
    /// unknown id, an operand the derivation lacks, an undeclared type), a capability's own answer on its
    /// arguments ([`crate::invoke::Classified::Refused`]: outside its domain or contract, undefined, a malformed
    /// call, a failure that is not a limit), the provenance of a supplied operation, or a step that broke its
    /// declared cost. **Known exceptions (DB-34):** an operand the ALU finds unknown (`AluError::Undetermined`) is
    /// missing information, not an evaluation, but is counted as one (against rule 5) until D4 gives it a pending
    /// record; a broken cost contract is a defect in the step, not an evaluation. Every bound a transform meets has its own variant ([`Self::Bound`], [`Self::ResultBound`],
    /// [`Self::Range`], [`Self::Spent`], and budgets inside [`Self::State`], [`Self::Write`], [`Self::Effect`]).
    Invalid(String),
    /// A declared execution bound refused this application: the program's step bound
    /// ([`crate::invoke::Classified::StepBound`]) or another declared limit ([`crate::invoke::Classified::ExecBound`]:
    /// the ALU's result or work bits, the store's size, a contract's per-call step allowance). Counted apart ([`CycleOutcome::bound_refused_by_kind`]); the
    /// cycle goes on.
    Bound,
    /// The allowance the driver gave (the rest of the kind's work account) ran out: the driver stops, `Spent`.
    Spent,
    /// The Result is beyond the caller's result bound ([`super::ResultBound`]). Not an execution bound: it is not
    /// counted in [`CycleOutcome::bound_refused_by_kind`] (the numeric read has always counted only the ALU's).
    ResultBound,
    /// A derivation's depth past the graph's 64-bit integers (the level an exhaustive binding writes). A bound of
    /// the representation, so a cut ([`CutBy::Range`]), as [`effects::Refusal::Range`] is for a value.
    Range,
    /// The graph's state did not let the step decide what its application is ([`Undecided`]). Not an evaluation
    /// of the candidate: a cut ([`CutBy::Undecided`]), so a search that met one is not complete (rule 5).
    Undecided(Undecided),
}

/// Why a step could not decide what its application is, from the graph it read ([`RefusalReason::Undecided`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Undecided {
    /// A saved proposal lost its support before execution.
    IneligibleResult { node: NodeId },
    /// A saved proposal names a quantity that is no longer current, and why ([`crate::slots::not_current`]). A
    /// superseded one stays readable as history.
    NotCurrent {
        node: NodeId,
        cause: crate::slots::NotCurrentCause,
    },
    /// Whether an equivalent held Result may stand for this application could not be decided
    /// ([`super::selection::is_eligible`]).
    Eligibility(super::selection::EligibilityError),
    /// The graph retains two distinct Results that are this one computation (rule 4 says there is one): which one
    /// the application is cannot be chosen here.
    Ambiguous { first: NodeId, second: NodeId },
}

impl std::fmt::Display for Undecided {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Undecided::IneligibleResult { node } => {
                write!(f, "Result {node} is no longer eligible")
            }
            Undecided::NotCurrent { node, cause } => {
                write!(f, "quantity {node} is no longer current: {cause}")
            }
            Undecided::Eligibility(e) => write!(f, "{e}"),
            Undecided::Ambiguous { first, second } => {
                write!(
                    f,
                    "Results {first} and {second} are one retained computation"
                )
            }
        }
    }
}

/// What a refusal says about the search ([`RefusalReason::class`]): the alternative was evaluated and failed on its
/// own terms, or a bound removed it before it could be (a cut, [`CutBy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalClass {
    /// Evaluated: undefined on its operands, malformed, or refused by the graph for what it is. Not a cut.
    Evaluated,
    /// A caller's execution bound ([`RefusalReason::Bound`]; [`CutBy::Bound`]).
    Bound,
    /// The caller's result bound ([`RefusalReason::ResultBound`]; [`CutBy::ResultBound`]).
    ResultBound,
    /// A budget: the graph's state budget, the write contract's room, an entity's version bound or a program's
    /// work bound ([`CutBy::Budget`]).
    Budget,
    /// A value beyond the graph's 64 bits: an effect's ([`effects::Refusal::Range`]) or a derivation's depth
    /// ([`RefusalReason::Range`]); [`CutBy::Range`].
    Range,
    /// The driver's allowance ran out: the cycle stops ([`CutBy::Spent`]).
    Spent,
    /// The step could not decide what its application is ([`RefusalReason::Undecided`]; [`CutBy::Undecided`]).
    Undecided,
}

impl RefusalReason {
    /// Whether this refusal is an evaluation or a cut, and which. Exhaustive over every nested reason (no
    /// wildcard): a new reason must be classified here before it compiles.
    pub fn class(&self) -> RefusalClass {
        use effects::Refusal as E;
        use RefusalClass as C;
        let state = |e: &StateError| match e {
            StateError::Budget(_) => C::Budget,
            StateError::NoBudgets
            | StateError::NoNode(_)
            | StateError::OccurrenceNotPrepared
            | StateError::Weight
            | StateError::Malformed(_) => C::Evaluated,
        };
        let write = |w: &crate::cycle::WriteRefusal| {
            use crate::cycle::WriteRefusal as W;
            match w {
                W::Budget(_) | W::Traversal(super::selection::EligibilityError::Budget) => {
                    C::Budget
                }
                W::Traversal(_) => C::Evaluated,
                W::NoNode(_)
                | W::NoToken
                | W::ProtectedRelation(_)
                | W::ReservedSequence
                | W::ReservedLexical
                | W::Weight
                | W::RowWidth(_)
                | W::NoReference
                | W::Kind(_)
                | W::NoNew(_)
                | W::Identity(_)
                | W::Cycle
                | W::NoLocalNew { .. } => C::Evaluated,
                W::State(e) => state(e),
            }
        };
        match self {
            RefusalReason::Effect(r) => match r {
                E::Versions { .. } | E::Budget(_) => C::Budget,
                E::Range { .. } => C::Range,
                E::State(e) => state(e),
                E::Write(w) => write(w),
                E::Bindings(_)
                | E::Unread { .. }
                | E::Negative { .. }
                | E::NotInteger { .. }
                | E::Effect(_)
                | E::Mode(_)
                | E::Identity => C::Evaluated,
            },
            RefusalReason::State(e) => state(e),
            RefusalReason::Write(w) => write(w),
            RefusalReason::Invalid(_) => C::Evaluated,
            RefusalReason::Bound => C::Bound,
            RefusalReason::Spent => C::Spent,
            RefusalReason::ResultBound => C::ResultBound,
            RefusalReason::Range => C::Range,
            RefusalReason::Undecided(_) => C::Undecided,
        }
    }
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
        Self::declare_in(&mut qlm_wgraph::TypedWrite::direct(g), max_roles)
            .expect("static type namespace")
    }

    /// Declare into the caller's transaction so a late name refusal rolls back earlier names.
    pub fn declare_in(
        g: &mut qlm_wgraph::TypedWrite<'_>,
        max_roles: usize,
    ) -> Result<Self, qlm_wgraph::StateError> {
        Ok(CycleTypes {
            quantity: QuantityTypes::declare_in(g)?,
            effect: EffectTypes::declare_in(g, max_roles)?,
            rejected: g.intern(super::REJECTED)?,
        })
    }
}

/// One applied step of a derivation.
#[derive(Clone, Debug, PartialEq)]
pub struct StepRecord {
    /// Ordinal of this application in the run's committed chain list.
    /// Two applications may refer to exactly the same Result node.
    pub application: usize,
    /// Requested offer for this use, even if the Result was held already.
    pub offer: Option<Id>,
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
    /// Each step's selected offer. Templates abstract over these uses.
    pub offers: Vec<Option<Id>>,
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
    /// Per-step offers, including the rejected step even if its nodes were released.
    pub offers: Vec<Option<Id>>,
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
    /// Whether the search covered everything it was given, or which bounds removed something ([`Completeness`]).
    pub completeness: Completeness,
}

/// Whether a cycle's search was complete (E7). A commitment may rest only on a complete search
/// (`docs/architecture/deferred-commitment.md`): a share among the alternatives a bound left is not certainty.
///
/// **What counts.** A cut is anything a bound removed before it was evaluated ([`CutBy`]). An alternative that was
/// evaluated and failed is not a cut: a goal test's rejection, and a refusal [`RefusalReason::class`] calls
/// [`RefusalClass::Evaluated`] (undefined on its operands, not an integer, malformed, refused by the graph or the
/// write contract for what it is). Every other refusal is a cut of its class: the caller's execution bound
/// ([`CutBy::Bound`]), its result bound ([`CutBy::ResultBound`]), a budget of the graph, the write contract, an
/// entity's versions or a program's work ([`CutBy::Budget`]), a value beyond 64 bits ([`CutBy::Range`]); a
/// transform's own top-k is [`CutBy::TopK`]. **Declared exclusions are not cuts:** a proposal at −∞ and a kind whose
/// prior is −∞ were excluded by the model's data, not by a bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Completeness {
    /// No bound removed anything: every proposal was applied and every continued derivation was extended until
    /// none was left.
    Complete,
    /// Each bound that removed something, once, in [`CutBy`]'s declaration order, with what it removed.
    Cut(Vec<CutBy>),
}

/// A bound that removed part of a search, and how much ([`Completeness::Cut`]). Alternatives that were evaluated
/// and rejected are not cuts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutBy {
    /// [`super::Cut::Applied`]: candidates left unapplied once `beam` had been applied, summed over depths.
    Beam { not_applied: usize },
    /// [`super::Cut::Parents`]: continued derivations dropped when the frontier was cut to `beam`.
    Parents { dropped: usize },
    /// [`super::Dedup::Template`]: candidates dropped as repeating a template already proposed at that depth.
    Dedup { dropped: usize },
    /// Proposals refused because their derivation already had `max_branches` independent branches.
    Branches { refused: usize },
    /// Applications a caller's execution bound refused ([`RefusalReason::Bound`]).
    Bound { refused: usize },
    /// Applications whose Result was beyond the caller's result bound ([`RefusalReason::ResultBound`]).
    ResultBound { refused: usize },
    /// Applications a budget refused ([`RefusalClass::Budget`]: graph state, write room, versions, program work),
    /// under [`super::OnStateRefusal::Refuse`].
    Budget { refused: usize },
    /// Applications whose value was beyond the effect state's 64 bits ([`RefusalClass::Range`]).
    Range { refused: usize },
    /// Eligible alternatives a transform's top-k bound left unexamined ([`Proposed::unexamined`]).
    TopK { unexamined: usize },
    /// Derivations that asked to continue at the last depth `max_steps` allows, so were never extended.
    MaxSteps { unextended: usize },
    /// The cycle stopped at the first depth with an accepted derivation (`depth` levels searched); deeper
    /// levels were not explored. Complete only for a consumer whose declared scope is at most `depth`.
    Stopped { depth: usize },
    /// A work or expansion account ran out ([`Status::Spent`]).
    Spent,
    /// The caller cancelled ([`Status::Cancelled`]).
    Cancelled,
    /// The graph's budget refused a step, or the enclosing scope refused the commit ([`Status::Full`]).
    Full,
    /// The scoped route ([`super::run_cycle_scoped`]) kept the best `keep` accepted chains and released the rest.
    Keep { released: usize },
    /// Applications the graph's state left undecided ([`RefusalReason::Undecided`]).
    Undecided { refused: usize },
}

impl Completeness {
    /// `Complete` when `cuts` is empty, else `Cut` with the cuts sorted into declaration order.
    pub fn from_cuts(mut cuts: Vec<CutBy>) -> Completeness {
        if cuts.is_empty() {
            return Completeness::Complete;
        }
        cuts.sort_by_key(CutBy::rank);
        Completeness::Cut(cuts)
    }

    /// Adds `cut`, keeping declaration order. A cut of a kind already reported replaces it (each kind is
    /// reported once).
    pub fn add(&mut self, cut: CutBy) {
        let mut cuts = match std::mem::replace(self, Completeness::Complete) {
            Completeness::Complete => Vec::new(),
            Completeness::Cut(c) => c,
        };
        cuts.retain(|c| c.rank() != cut.rank());
        cuts.push(cut);
        *self = Completeness::from_cuts(cuts);
    }

    pub fn is_complete(&self) -> bool {
        *self == Completeness::Complete
    }
}

impl CutBy {
    /// Declaration order: the order a report lists cuts in.
    fn rank(&self) -> u8 {
        match self {
            CutBy::Beam { .. } => 0,
            CutBy::Parents { .. } => 1,
            CutBy::Dedup { .. } => 2,
            CutBy::Branches { .. } => 3,
            CutBy::Bound { .. } => 4,
            CutBy::ResultBound { .. } => 5,
            CutBy::Budget { .. } => 6,
            CutBy::Range { .. } => 7,
            CutBy::TopK { .. } => 8,
            CutBy::MaxSteps { .. } => 9,
            CutBy::Stopped { .. } => 10,
            CutBy::Spent => 11,
            CutBy::Cancelled => 12,
            CutBy::Full => 13,
            CutBy::Keep { .. } => 14,
            CutBy::Undecided { .. } => 15,
        }
    }

    /// The cut's name, as reported to Python.
    pub fn name(&self) -> &'static str {
        match self {
            CutBy::Beam { .. } => "beam",
            CutBy::Parents { .. } => "parents",
            CutBy::Dedup { .. } => "dedup",
            CutBy::Branches { .. } => "branches",
            CutBy::Bound { .. } => "bound",
            CutBy::ResultBound { .. } => "result_bound",
            CutBy::Budget { .. } => "budget",
            CutBy::Range { .. } => "range",
            CutBy::TopK { .. } => "top_k",
            CutBy::MaxSteps { .. } => "max_steps",
            CutBy::Stopped { .. } => "stopped",
            CutBy::Spent => "spent",
            CutBy::Cancelled => "cancelled",
            CutBy::Full => "full",
            CutBy::Keep { .. } => "keep",
            CutBy::Undecided { .. } => "undecided",
        }
    }

    /// What the cut removed (or, for `Stopped`, the depth searched); 0 for the status cuts.
    pub fn count(&self) -> usize {
        match *self {
            CutBy::Beam { not_applied: n }
            | CutBy::Parents { dropped: n }
            | CutBy::Dedup { dropped: n }
            | CutBy::Branches { refused: n }
            | CutBy::Bound { refused: n }
            | CutBy::ResultBound { refused: n }
            | CutBy::Budget { refused: n }
            | CutBy::Range { refused: n }
            | CutBy::TopK { unexamined: n }
            | CutBy::MaxSteps { unextended: n }
            | CutBy::Stopped { depth: n }
            | CutBy::Keep { released: n }
            | CutBy::Undecided { refused: n } => n,
            CutBy::Spent | CutBy::Cancelled | CutBy::Full => 0,
        }
    }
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
    ) -> Result<Proposed, super::TransformError>;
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
    /// The transform's scorer ([`super::Scorer`]): at proposal it scores the ops the transform offers; after
    /// execution, the children one depth applied (each child's last step being this transform's).
    fn scorer(&self) -> &dyn super::Scorer;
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
    ) -> Result<Decision, super::GoalTestError>;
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
    ) -> Result<Decision, super::GoalTestError> {
        Ok(self(g, t, results, at).into())
    }
}
