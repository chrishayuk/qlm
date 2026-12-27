//! How a cycle ended: its status, its outcome and how complete the search was.

use super::*;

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
    /// [`crate::cycle::Cut::Applied`]: candidates left unapplied once `beam` had been applied, summed over depths.
    Beam { not_applied: usize },
    /// [`crate::cycle::Cut::Parents`]: continued derivations dropped when the frontier was cut to `beam`.
    Parents { dropped: usize },
    /// [`crate::cycle::Dedup::Template`]: candidates dropped as repeating a template already proposed at that depth.
    Dedup { dropped: usize },
    /// Proposals refused because their derivation already had `max_branches` independent branches.
    Branches { refused: usize },
    /// Applications a caller's execution bound refused ([`RefusalReason::Bound`]).
    Bound { refused: usize },
    /// Applications whose Result was beyond the caller's result bound ([`RefusalReason::ResultBound`]).
    ResultBound { refused: usize },
    /// Applications a budget refused ([`RefusalClass::Budget`]: graph state, write room, versions, program work),
    /// under [`crate::cycle::OnStateRefusal::Refuse`].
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
    /// The scoped route ([`crate::cycle::run_cycle_scoped`]) kept the best `keep` accepted chains and released the rest.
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
