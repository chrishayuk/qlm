//! **Quantity.** What a computation over values writes on the working graph: a Result node with its exact value and
//! the `derived_from` edges to its operands ([`graph`]), the operations a capability can be offered as ([`Transform`])
//! and the domains its inputs are checked against ([`Domain`]), and the supplied ALU operations as invocable programs
//! ([`supplied`]).
//!
//! The numeric read that parsed quantity mentions from text, derived over them and said the values was retired on
//! 2026-12-30 (docs/release/retirement.md): what remains is what graph calls and capability invocation use.

pub mod graph;
pub mod supplied;
mod transform;

pub use transform::{Domain, Transform};
