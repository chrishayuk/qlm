//! Typed errors: every invalid application of an operation is one of these.

use std::fmt;

use crate::op::AluOp;
use crate::value::{SymbolId, ValueKind};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AluError {
    /// The operation was given the wrong number of operands.
    Arity {
        op: AluOp,
        expected: usize,
        found: usize,
    },
    /// An operand's kind is not accepted by the operation (no implicit coercions).
    TypeMismatch { op: AluOp, found: Vec<ValueKind> },
    /// `Quot` or `Mod` given a non-integral number.
    NotInteger { op: AluOp },
    /// Division, quotient or remainder by zero.
    DivisionByZero { op: AluOp },
    /// An operand is an unknown; the ALU does not evaluate symbolically.
    Undetermined { op: AluOp, symbol: SymbolId },
    /// The operation's intermediate work would exceed the caller's work bound (checked before
    /// computing; `bits` is the bound derived from the operands' sizes).
    WorkExceeded { op: AluOp, bits: u64, limit: u64 },
    /// The result exceeds the caller's result bound.
    ResultTooLarge { op: AluOp, bits: u64, limit: u64 },
}

/// The three ways an application can fail, which callers must treat differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorClass {
    /// The application is meaningless (wrong arity, kind, integrality, or a zero divisor). Retrying
    /// with the same operands can never succeed.
    Invalid,
    /// An operand is unknown: the application may be valid once the unknown is determined. This is
    /// not a failure of the computation, only of what is known.
    Undetermined,
    /// A caller-supplied bound was reached. The application may be valid under other bounds.
    Resource,
}

impl AluError {
    /// Which of the three classes this error belongs to.
    pub fn class(&self) -> ErrorClass {
        match self {
            AluError::Arity { .. }
            | AluError::TypeMismatch { .. }
            | AluError::NotInteger { .. }
            | AluError::DivisionByZero { .. } => ErrorClass::Invalid,
            AluError::Undetermined { .. } => ErrorClass::Undetermined,
            AluError::WorkExceeded { .. } | AluError::ResultTooLarge { .. } => ErrorClass::Resource,
        }
    }

    /// The operation that failed.
    pub fn op(&self) -> AluOp {
        match self {
            AluError::Arity { op, .. }
            | AluError::TypeMismatch { op, .. }
            | AluError::NotInteger { op }
            | AluError::DivisionByZero { op }
            | AluError::Undetermined { op, .. }
            | AluError::WorkExceeded { op, .. }
            | AluError::ResultTooLarge { op, .. } => *op,
        }
    }
}

impl fmt::Display for AluError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AluError::Arity {
                op,
                expected,
                found,
            } => write!(f, "{op}: expected {expected} operands, found {found}"),
            AluError::TypeMismatch { op, found } => {
                let kinds: Vec<String> = found.iter().map(|k| k.to_string()).collect();
                write!(f, "{op}: not defined on ({})", kinds.join(", "))
            }
            AluError::NotInteger { op } => write!(f, "{op}: operands must be integers"),
            AluError::DivisionByZero { op } => write!(f, "{op}: division by zero"),
            AluError::Undetermined { op, symbol } => {
                write!(f, "{op}: operand ?{} is undetermined", symbol.0)
            }
            AluError::WorkExceeded { op, bits, limit } => {
                write!(
                    f,
                    "{op}: needs intermediates of up to {bits} bits, work limit is {limit}"
                )
            }
            AluError::ResultTooLarge { op, bits, limit } => {
                write!(f, "{op}: result has {bits} bits, result limit is {limit}")
            }
        }
    }
}

impl std::error::Error for AluError {}
