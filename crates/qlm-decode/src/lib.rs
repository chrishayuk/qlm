//! Q-LM decoders: from evidence or states to next-token distributions.
//!
//! - [`signed`]: the signed log-linear decoder over structured evidence features, with
//!   parallel, deterministic damped-Newton fitting;
//! - [`linear`]: the linear-softmax readout (a state times a weight matrix), with a parallel,
//!   deterministic objective and gradient for an external optimiser.

pub mod linear;
pub mod signed;

pub use signed::*;
