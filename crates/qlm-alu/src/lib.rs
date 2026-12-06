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
//!   The remainder is never negative, whatever the signs: `(7, 3)` gives 2 and 1, `(-7, 3)` gives
//!   -3 and 2, `(7, -3)` gives -2 and 1, `(-7, -3)` gives 3 and 2. A zero divisor is an error
//!   ([`AluError::DivisionByZero`]), never a value. This is the one definition of `QUOT` and
//!   `MOD` for the engine and for every reference it is qualified against (the fast evaluator
//!   of `qlm-synth`, and q-lm's Python, Z3 and Lean references since 2026-12-06).
//! - `Eq` compares two values of the same kind: booleans with booleans, references with
//!   references (by node identity), and numbers with numbers. **Numbers compare by numeric value
//!   across the integer/rational distinction** (`EQ 2 4/2` is true; since rationals are canonical,
//!   an integral value is always an `Int`, so this only matters for values built by other means).
//!   Any other pairing is a type mismatch, not `false`. `Lt` and `Gt` order numbers only.
//! - References are opaque node identities, the same identity as `qlm_wgraph::basics::NodeId` (a `usize`
//!   index): see [`NodeId::from_index`] and [`NodeId::index`].
//! - Any operation with an unknown operand fails with [`AluError::Undetermined`]: the ALU never
//!   guesses. Symbolic evaluation is a separate, later component.
//! - Every failed application is an [`AluError`] in one of three [`ErrorClass`]es: invalid (never
//!   valid with these operands), undetermined (an unknown operand), or resource (a bound reached).
//! - Work and result size are bounded by caller-supplied [`Limits`]. The work bound is checked from
//!   operand sizes *before* computing (see `Alu::check_work` for the table of bounds).
//!
//! # Panics
//! `Alu::apply` does not panic for any operands constructed through this crate's public API. It
//! relies on the allocator: with [`Limits::unbounded`] an application can request memory in
//! proportion to its operands, and allocation failure aborts the process as usual in Rust. Under
//! [`Limits::bounded`] every application's intermediates are bounded by `work_bits`.
//!
//! # Text form
//! Values print and parse canonically (`12`, `-7/3`, `true`, `@5` for a node reference, `?3` for an
//! unknown); operations by name. The format is versioned by [`TEXT_FORMAT`].

mod alu;
mod error;
mod limits;
pub mod number;
mod op;
mod value;

pub use alu::Alu;
pub use error::{AluError, ErrorClass};
pub use limits::Limits;
pub use op::{AluOp, ParseOpError};
pub use value::{NodeId, ParseValueError, Ratio, SymbolId, Value, ValueKind};

/// Version of the canonical text form of values ([`Value`]'s `Display`/`FromStr`) and operation
/// names ([`AluOp::name`]). Bump on any change to either, so stored traces and rule files can be
/// checked.
pub const TEXT_FORMAT: &str = "qlm-alu/1";

/// Re-exported so callers construct values with the same integer and rational types.
pub use num_bigint::BigInt;
pub use num_rational::BigRational;
