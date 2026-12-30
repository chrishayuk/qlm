//! `qlm-program`: what an acquired program IS: its representation, its executable forms, its
//! composition, and acquired programs promoted to operations. How programs are ACQUIRED is
//! `qlm-synth`. Programs are data (graphs, or rule text loaded at run time). Nothing in this crate
//! knows any task or algorithm.
//!
//! # The machine ([`store`], [`step`])
//! Registers and bounded memory with atomic writes, and one budgeted, traced instruction at a time over them. Neither
//! knows about control flow: which instruction runs next is a rule's or a graph's decision.
//!
//! # Rules
//! A [`Rule`] is a pattern and a transition:
//! - **pattern:** a control label, plus zero or more comparisons `a REL b` between operands
//!   (registers or literal values), where `REL` is `<`, `=` or `>`, evaluated by the ALU's `LT`,
//!   `EQ` and `GT`;
//! - **transition:** one instruction (see [`step`]) and the next control label.
//!
//! Loops are cycles among labels; branches are rules that share a label and differ in their
//! comparisons; termination is a rule whose instruction is `HALT`. None of these is a construct
//! of the executor.
//!
//! # Execution ([`rules::run`])
//! At each step exactly one rule must match the current label and state:
//! - none matches: [`RunError::NoRule`];
//! - more than one matches: [`RunError::Ambiguous`] (a rule set must be deterministic; the executor
//!   never picks one);
//! - a comparison the ALU cannot evaluate (for example an unknown operand): [`RunError::Test`];
//!   a comparison reading a missing register: [`RunError::TestRead`]. All tests of all rules with
//!   the current label are evaluated before choosing, so this does not depend on test order.
//!
//! Then the instruction runs through the [`step`] machine (atomic, budgeted, traced) and the label
//! moves on. Every choice is logged ([`Selection`]: step, label, rule, values read), and
//! [`rules::verify_run`] re-executes a run to check the choices as well as the instructions. Execution ends at `HALT`, at the first error, or when the machine's step budget is
//! spent. Comparisons cost no machine steps.
//!
//! # Program graphs ([`graph`]) and composition ([`compose`])
//! The node-and-table form in which programs are acquired; [`graph::ProgramGraph::to_rules`] gives
//! the equivalent rule set. A graph may call OPERATIONS (programs acquired earlier, promoted to one
//! action `dst := L(args)` and carried by the graph as data); [`exec`] runs any graph exactly,
//! calls included. An operation may have several results (`dsts := L(args)`, one destination per
//! declared output), and a call may confine what its callee reads to a window of the caller's
//! memory (`base + stride * i`, `0 <= i < len`, read-only): see [`graph::Call`], [`graph::Memory`]
//! and [`exec`]. No operation writes its caller's memory.
//!
//! # Rules as an operation ([`lower`])
//! The way back from rules to a graph, for a program held as rules: exact, or refused.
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
//!
//! # Text form
//! One rule per line: `IF <label> [<a> <rel> <b>]... THEN <instruction> GOTO <label>`. Labels use
//! `A-Z a-z 0-9 _ : | . -`. Blank lines and (optionally indented) lines starting with `--` are
//! ignored. Parsing takes caller-supplied [`ParseLimits`] (literal length is checked before any
//! arithmetic).

pub mod capability;
pub mod compose;
pub mod contract;
pub mod effect;
pub mod exec;
pub mod graph;
pub mod lower;
pub mod modes;
pub mod primitive;
pub mod rules;
pub mod step;
pub mod store;
pub mod template;

// The rule form's types at the crate root; its executor is `rules::run` (and `rules::verify_run`), so
// that a bare `run` is not mistaken for the graph executor (`exec::run`).
pub use rules::{
    parse_rule, parse_rules, ParseError, Recorded, Rel, Rule, RunError, Selection, Test,
};
