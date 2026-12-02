//! `qlm-synth`: acquisition of executable program graphs from input/output examples.
//!
//! The caller supplies everything task-related ([`task`]): the register frame, the vocabulary
//! of instructions, the output register and the examples. This crate supplies only general
//! machinery:
//! - [`space`]: the candidates for one node, with provable duplicates removed;
//! - [`search`]: exact-execution search, lazily guided by the examples' own executions;
//! - [`exact`]: acceptance on the exact engine (`qlm-program` over `qlm-step`/`qlm-alu`);
//! - [`refine`]: counterexample-guided refinement, fewest nodes first.
//!
//! Learning here is search and refinement against observations: no neural network, no gradient,
//! no algorithm templates. Acquired programs are data ([`qlm_program::graph::ProgramGraph`]).

pub mod eval;
pub mod exact;
pub mod refine;
pub mod search;
pub mod space;
pub mod task;
