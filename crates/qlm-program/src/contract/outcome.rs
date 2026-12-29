//! What a call under a contract gave. The kinds of refusal are told apart, and a refusal never claims more
//! than is known: "outside domain" says the contract does not cover the arguments, not that the operation has
//! no answer on them. "Declined" is not here: it is an answer a model's selection may choose, not an outcome
//! of a call.

use crate::exec::ExecError;
use crate::step::StepError;
use crate::store::StoreError;
use qlm_alu::{AluError, Value};

/// Which limit a call reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Limit {
    /// The step allowance the program declares for one call of it on these arguments.
    OwnSteps,
    /// The budget shared by every call of the computation.
    TotalSteps,
    ResultBits,
    WorkBits,
    StoreBits,
    /// A store's cell capacity (supplied by the caller: [`crate::store::StoreError::CapacityExceeded`]).
    StoreCells,
    /// A step trace's bit budget ([`crate::step::StepError::TraceFull`]).
    TraceBits,
}

impl Limit {
    pub fn name(self) -> &'static str {
        match self {
            Limit::OwnSteps => "own_steps",
            Limit::TotalSteps => "total_steps",
            Limit::ResultBits => "result_bits",
            Limit::WorkBits => "work_bits",
            Limit::StoreBits => "store_bits",
            Limit::StoreCells => "store_cells",
            Limit::TraceBits => "trace_bits",
        }
    }
}

/// Why a call is not one of the program at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Malformed {
    Arity { expected: usize, given: usize },
    NotInteger { argument: usize },
}

/// The outcome of one call. Only [`Outcome::Success`] has a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Arguments inside the contract, and the program halted with its declared results.
    Success(Vec<Value>),
    /// The program has no qualified contract here.
    NoContract,
    /// The wrong number of arguments, or an argument that is not an integer.
    Malformed(Malformed),
    /// This argument is an integer outside its bounds. Found before the first step.
    OutsideDomain { argument: usize },
    /// The program itself reports that the operation has no result. Reserved: no program can report it in
    /// version 1, where such cases must lie outside the bounds.
    Undefined,
    /// A limit was reached.
    Exhausted(Limit),
    /// Any other execution error, or a result of the wrong type.
    Failed(ExecError),
}

impl Outcome {
    /// A fixed name for traces and records.
    pub fn name(&self) -> &'static str {
        match self {
            Outcome::Success(_) => "success",
            Outcome::NoContract => "no contract",
            Outcome::Malformed(_) => "malformed call",
            Outcome::OutsideDomain { .. } => "outside domain",
            Outcome::Undefined => "undefined",
            Outcome::Exhausted(_) => "exhausted",
            Outcome::Failed(_) => "failed",
        }
    }

    pub fn values(&self) -> Option<&[Value]> {
        match self {
            Outcome::Success(v) => Some(v),
            _ => None,
        }
    }

    /// The nodes of the nested calls an error came through, outermost first (empty: the call itself).
    pub fn path(error: &ExecError) -> Vec<usize> {
        let (mut path, mut inner) = (Vec::new(), error);
        while let ExecError::Call { node, error } = inner {
            path.push(*node);
            inner = error;
        }
        path
    }

    /// The outcome an execution error is: a call refused by its contract, at any depth, is that refusal
    /// ([`Outcome::path`] says where); a reached limit, at any depth of nested calls, is
    /// [`Outcome::Exhausted`] with that limit; a wrong number of arguments is [`Outcome::Malformed`];
    /// everything else is [`Outcome::Failed`] with the error (which holds the path of nested calls).
    pub fn of_error(error: &ExecError) -> Outcome {
        let mut inner = error;
        while let ExecError::Call { error, .. } = inner {
            inner = error;
        }
        let limit = exec_limit(inner);
        match (limit, error) {
            (Some(l), _) => Outcome::Exhausted(l),
            _ if matches!(
                inner,
                ExecError::OutsideDomain { .. } | ExecError::NotInteger { .. }
            ) =>
            {
                match inner {
                    ExecError::OutsideDomain { argument, .. } => Outcome::OutsideDomain {
                        argument: *argument,
                    },
                    ExecError::NotInteger { argument, .. } => {
                        Outcome::Malformed(Malformed::NotInteger {
                            argument: *argument,
                        })
                    }
                    _ => unreachable!(),
                }
            }
            (None, ExecError::Arity { expected, given }) => Outcome::Malformed(Malformed::Arity {
                expected: *expected,
                given: *given,
            }),
            (None, e) => Outcome::Failed(e.clone()),
        }
    }
}

/// The limit an execution error reached, if it is one. Every variant of [`ExecError`], [`StepError`],
/// [`StoreError`] and [`AluError`] is named with no wildcard, so a new error must be classified as a limit or
/// not before this compiles: a bound never becomes a failure by omission.
fn exec_limit(e: &ExecError) -> Option<Limit> {
    match e {
        ExecError::Work => Some(Limit::TotalSteps),
        ExecError::Step(e) => step_limit(e),
        ExecError::Read(e) | ExecError::Memory(e) => store_limit(e),
        ExecError::Call { error, .. } => exec_limit(error),
        ExecError::Graph { .. }
        | ExecError::NoRule { .. }
        | ExecError::Compare { .. }
        | ExecError::NoMemory
        | ExecError::NoWindow
        | ExecError::WindowNotInteger { .. }
        | ExecError::WindowLength { .. }
        | ExecError::WindowOutsideMemory
        | ExecError::Outputs { .. }
        | ExecError::Operation
        | ExecError::Arity { .. }
        | ExecError::OutsideDomain { .. }
        | ExecError::NotInteger { .. }
        | ExecError::ResultType { .. } => None,
    }
}

fn step_limit(e: &StepError) -> Option<Limit> {
    match e {
        StepError::BudgetExhausted { .. } => Some(Limit::OwnSteps),
        StepError::TraceFull { .. } => Some(Limit::TraceBits),
        StepError::Alu(e) => alu_limit(e),
        StepError::Store(e) => store_limit(e),
        StepError::NotAnAddress { .. } | StepError::Halted => None,
    }
}

fn store_limit(e: &StoreError) -> Option<Limit> {
    match e {
        StoreError::SizeExceeded { .. } => Some(Limit::StoreBits),
        StoreError::CapacityExceeded { .. } => Some(Limit::StoreCells),
        StoreError::NoRegister { .. }
        | StoreError::ReadOnly { .. }
        | StoreError::ReadOnlyMemory
        | StoreError::Unset { .. }
        | StoreError::NotAnAddress { .. }
        | StoreError::OutsideWindow { .. }
        | StoreError::WindowLength { .. } => None,
    }
}

fn alu_limit(e: &AluError) -> Option<Limit> {
    match e {
        AluError::ResultTooLarge { .. } => Some(Limit::ResultBits),
        AluError::WorkExceeded { .. } => Some(Limit::WorkBits),
        AluError::Arity { .. }
        | AluError::TypeMismatch { .. }
        | AluError::NotInteger { .. }
        | AluError::DivisionByZero { .. } => None,
        // Known exception (DB-34, owner Q-systems D4): an unknown operand is missing information, not a limit and
        // not a failure, but the contract has no pending outcome, so it becomes `Failed` and the cycle counts it
        // as evaluated (rule 5). D4 changes this arm: a pending record the cycle can resume.
        AluError::Undetermined { .. } => None,
    }
}
