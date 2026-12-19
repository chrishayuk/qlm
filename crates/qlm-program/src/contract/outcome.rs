//! What a call under a contract gave. The kinds of refusal are told apart, and a refusal never claims more
//! than is known: "outside domain" says the contract does not cover the arguments, not that the operation has
//! no answer on them. "Declined" is not here: it is an answer a model's selection may choose, not an outcome
//! of a call.

use crate::exec::ExecError;
use qlm_alu::{AluError, Value};
use qlm_step::StepError;
use qlm_store::StoreError;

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
}

impl Limit {
    pub fn name(self) -> &'static str {
        match self {
            Limit::OwnSteps => "own_steps",
            Limit::TotalSteps => "total_steps",
            Limit::ResultBits => "result_bits",
            Limit::WorkBits => "work_bits",
            Limit::StoreBits => "store_bits",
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
        let limit = match inner {
            ExecError::Work => Some(Limit::TotalSteps),
            ExecError::Step(StepError::BudgetExhausted { .. }) => Some(Limit::OwnSteps),
            ExecError::Step(StepError::Alu(AluError::ResultTooLarge { .. })) => {
                Some(Limit::ResultBits)
            }
            ExecError::Step(StepError::Alu(AluError::WorkExceeded { .. })) => Some(Limit::WorkBits),
            ExecError::Step(StepError::Store(StoreError::SizeExceeded { .. }))
            | ExecError::Read(StoreError::SizeExceeded { .. })
            | ExecError::Memory(StoreError::SizeExceeded { .. }) => Some(Limit::StoreBits),
            _ => None,
        };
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
