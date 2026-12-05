//! `qlm-synth`: acquisition of executable program graphs from input/output examples.
//!
//! The caller supplies everything task-related ([`task`]): the register frame, the vocabulary
//! of instructions, the output register and the examples. This crate supplies only general
//! machinery:
//! - [`space`]: the candidates for one node, with provable duplicates removed, including calls of
//!   previously acquired programs promoted to operations (data, unnamed; executed by their graphs);
//! - [`library`]: previously acquired programs offered as reusable blocks (data, unnamed);
//! - [`partial`]: nodes whose control is kept undecided until the examples tell controls apart;
//! - [`run`]: every example executed on a partial program as far as it is defined;
//! - [`search`]: exact-execution search, lazily guided by the examples' own executions;
//! - [`exact`]: acceptance on the exact engine (`qlm-program` over `qlm-step`/`qlm-alu`);
//! - [`refine`]: counterexample-guided refinement, fewest nodes first;
//! - [`term`], [`observe`], [`enumerate`]: compositions without control flow, searched bottom up over
//!   retained results and lowered to program graphs;
//! - [`budget`]: one account of work across stages;
//! - [`json`]: the request/result interface of the `qlm-synth` binary.
//!
//! Learning here is search and refinement against observations: no neural network, no gradient,
//! no algorithm templates. Acquired programs are data ([`qlm_program::graph::ProgramGraph`]).

pub mod budget;
pub mod cache;
pub mod enumerate;
pub mod eval;
pub mod exact;
pub mod json;
pub mod library;
pub mod observe;
pub mod partial;
pub mod refine;
pub mod run;
pub mod search;
pub mod space;
pub mod task;
pub mod term;
