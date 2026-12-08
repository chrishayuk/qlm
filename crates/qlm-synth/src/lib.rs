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
//! - [`address`]: which acquired capabilities to offer, by their executions on the examples;
//! - [`rows`]: behaviour rows, an operator's executions with one argument free, indexed by output
//!   (generic experimental machinery; no stage uses it unless a caller does);
//! - [`subgoal`]: what a hypothesised last step leaves to be computed, and its refutation by rows
//!   (optional: no stage calls it);
//! - [`budget`]: one account of work across stages;
//! - [`stages`]: selection, terms and graphs on one account;
//! - [`effect`]: effect acquisition, the smallest effect (per role keep, unknown or a term) consistent
//!   with observed state transitions, checked by executing it;
//! - [`compose`]: promotion of an invoke-only cycle template into one program, verified on the caller's cases
//!   (a functional test) and admitted with its provenance;
//! - [`json`]: the request/result interface of the `qlm-synth` binary.
//!
//! Learning here is search and refinement against observations: no neural network, no gradient,
//! no algorithm templates. Acquired programs are data ([`qlm_program::graph::ProgramGraph`]).

pub mod address;
pub mod budget;
pub mod cache;
pub mod compose;
pub mod effect;
pub mod enumerate;
pub mod eval;
pub mod exact;
pub mod import;
pub mod json;
pub mod library;
pub mod observe;
pub mod partial;
pub mod refine;
pub mod rows;
pub mod run;
pub mod search;
pub mod space;
pub mod stages;
pub mod subgoal;
pub mod task;
pub mod term;
