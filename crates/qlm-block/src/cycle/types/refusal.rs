//! Why a step was not applied: the refusal, its reason and its class.

use super::*;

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
    /// The Result is beyond the caller's result bound ([`crate::cycle::ResultBound`]). Not an execution bound: it is not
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
    /// ([`crate::cycle::selection::is_eligible`]).
    Eligibility(crate::cycle::selection::EligibilityError),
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
                W::Budget(_) | W::Traversal(crate::cycle::selection::EligibilityError::Budget) => {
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
