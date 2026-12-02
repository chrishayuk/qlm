//! `qlm-alu`: the exact arithmetic-logic unit of the Q-LM compute engine.
//!
//! This crate is the *mill*: it applies one primitive operation to typed exact values and
//! returns a typed exact value or a typed error. It knows nothing about registers, memory,
//! programs, rules, loops or tasks; those belong to other crates, and the programs that run on
//! this machinery are meant to be *acquired*, not written here.
//!
//! # Values
//! [`Value`] is one of: an arbitrary-precision integer, an exact rational (always in lowest terms
//! and never integral; see [`Value::from_ratio`]), a boolean, a reference to a graph node, or an
//! unknown (a symbol whose value is not determined).
//!
//! # Operations
//! [`AluOp`] is the whole instruction set: `Add Sub Mul Div Quot Mod Neg Eq Lt Gt And Or Not`.
//! There are no composite or task-specific operations (no factorial, no gcd, no sort).
//!
//! # Semantics
//! - No implicit coercions between kinds: a boolean is not a number, a reference is not a number.
//!   Integers and rationals are both numbers and mix freely; a numeric result that is integral is
//!   always returned as [`Value::Int`].
//! - `Div` is exact division (`7 / 2 = 7/2`). `Quot` and `Mod` are Euclidean and defined on
//!   integers only: for `b != 0`, `a = b * quot(a, b) + mod(a, b)` with `0 <= mod(a, b) < |b|`.
//! - `Eq` compares two values of the same kind (numbers with numbers, booleans with booleans,
//!   references with references). `Lt` and `Gt` order numbers only.
//! - Any operation with an unknown operand fails with [`AluError::Undetermined`]: the ALU never
//!   guesses. Symbolic evaluation is a separate, later component.
//! - Every invalid application is an [`AluError`]; nothing panics on any input.
//! - Size is bounded by caller-supplied [`Limits`]; exceeding them is
//!   [`AluError::ResourceExhausted`], checked before an expensive operation is attempted.

mod alu;
mod error;
mod limits;
mod op;
mod value;

pub use alu::Alu;
pub use error::AluError;
pub use limits::Limits;
pub use op::{AluOp, ParseOpError};
pub use value::{NodeId, Ratio, SymbolId, Value, ValueKind};

/// Re-exported so callers construct values with the same integer and rational types.
pub use num_bigint::BigInt;
pub use num_rational::BigRational;
