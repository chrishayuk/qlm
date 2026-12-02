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
    /// The result would exceed the caller's size limit (checked before computing where possible).
    ResourceExhausted { op: AluOp, bits: u64, limit: u64 },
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
            AluError::ResourceExhausted { op, bits, limit } => {
                write!(
                    f,
                    "{op}: result needs at least {bits} bits, limit is {limit}"
                )
            }
        }
    }
}

impl std::error::Error for AluError {}
