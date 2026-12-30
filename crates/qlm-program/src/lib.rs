//! `qlm-program`: what an acquired program IS: its representation, its execution, its
//! composition, and acquired programs promoted to operations. How programs are ACQUIRED is
//! `qlm-synth`. Programs are data: graphs. Nothing in this crate
//! knows any task or algorithm.
//!
//! # The machine ([`store`], [`step`])
//! Registers and bounded memory with atomic writes, and one budgeted, traced instruction at a time over them. Neither
//! knows about control flow: which instruction runs next is a graph's decision.
//!
//! # Program graphs ([`graph`]) and composition ([`compose`])
//! The node-and-table form in which programs are acquired. A graph may call OPERATIONS (programs acquired earlier, promoted to one
//! action `dst := L(args)` and carried by the graph as data); [`exec`] runs any graph exactly,
//! calls included. An operation may have several results (`dsts := L(args)`, one destination per
//! declared output), and a call may confine what its callee reads to a window of the caller's
//! memory (`base + stride * i`, `0 <= i < len`, read-only): see [`graph::Call`], [`graph::Memory`]
//! and [`exec`]. No operation writes its caller's memory.
//!
//! # Labelled calls ([`modes`])
//! Calls served by an allowed order of modes (supplied primitive, acquired program, verified or
//! unverified native substitution) with every value labelled and every unserved call refused and
//! counted: nothing is substituted silently.
//!
//! # Execution contracts ([`contract`])
//! Where an acquired program may be run: per program, the box of integer arguments it is qualified on, the
//! limits of a call, and the contract each called program is held to. Content-addressed data, with the outcomes
//! of a call told apart (success, no contract, malformed, outside domain, undefined, exhausted, failed).
//!
//! # Effects ([`effect`])
//! A capability whose output is a change of state: per role, keep, make unknown, or set to the
//! result of a program over the event's number and the roles' values, all read from one snapshot;
//! or a read-only query. Content-addressed with the programs it runs; executed by [`exec`].
//!
//! # Templates ([`template`])
//! What a cycle derivation applied, to what (capabilities, effects or distribution steps by content id, operands relative to
//! the derivation), with order-free content identity and a JSON form. Data only: an invoke-only template is compiled
//! into a program by `qlm_synth::compose`.

pub mod capability;
pub mod compose;
pub mod contract;
pub mod effect;
pub mod exec;
pub mod graph;
pub mod modes;
pub mod primitive;
pub mod step;
pub mod store;
pub mod template;
