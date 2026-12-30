# qlm-program

Acquired programs as data. This crate holds what an acquired program IS. How programs are
ACQUIRED is `qlm-synth`. (Formerly `qlm-rule`.)

## Modules

- `graph`: program graphs, the single representation used for acquisition. A graph may call
  operations (programs acquired earlier, promoted to one action `dsts := L(args)`), optionally
  through a read-only window onto the caller's memory.
- `exec`: exact execution of any graph, calls included. `exec::call_traced` is the same call with
  its machine's step records kept within a caller-supplied trace bound; `exec::caller_memory` builds
  the memory a top-level call may read, so operations that read memory can be traced too.
- `compose`: a relabelled copy of one graph placed inside another.
- `capability`: content-addressed identity (`Id`, the SHA-256 of the canonical form) and the
  `Library` of operations, which merges without loss. `capability::json` is the one canonical JSON
  store form of a library and of the programs and operations in it; `qlm-synth` re-exports it.
- `modes`: labelled calls (supplied, acquired, verified, unverified native); a call no allowed mode
  can serve is refused and counted.
- `effect`: capabilities whose output is a change of state (per role `Keep`, `Unknown` or `Set` by a
  program, or a read-only query), read from one snapshot, content-addressed with their programs.
- `template`: what a cycle derivation applied, to what (capabilities, effects or distribution steps by
  content id, operands relative to the derivation), with order-free content identity and a JSON
  form. Data only: `qlm_block::cycle` writes templates, and `qlm_synth::compose::from_template`
  compiles an invoke-only one into a program.

## Tests (`cargo test -p qlm-program`)

- **Recorded programs (`tests/recorded_programs.rs`):** programs that earlier Python engines acquired, run by `exec::run`
  on the problems those engines solved with them. Every outcome, step count and register state between is as recorded.
  Nothing was learned again or corrected.
  - From traces (q-lm MID-COMPUTE-001): 720 problems and 94,452 states. 648 halt, and 72 fail at the recorded step,
    where the list maximum lacks a cell.
  - From inputs and outputs alone (q-lm MID-COMPUTE-004 and -007): 29 programs, among them products from sums, list sum
    and maximum, pointer chasing and the greatest common divisor. 1,640 problems and 597,329 states, with inputs up to
    10^12 and values up to 2^200. 1,639 answers are right, and the divisor at 10^12 spends its steps, as it did in Python.
- **Program graphs (`tests/graph.rs`):** a loop runs exactly; an empty cell is `NoRule`, never a guess; structural
  defects are reported.
- **Execution and calls (`tests/exec.rs`, `outputs.rs`, `window.rs`, `window_nesting.rs`):**
  nested calls, several results, windows.
- **Traced calls (`tests/exec_traced.rs`, `exec_traced_memory.rs`):** a traced call equals the
  untraced one, with or without caller memory; replay reproduces the final store.
- **Identity and libraries (`tests/capability.rs`, `capability_json.rs`, `canonical_settle.rs`,
  `interface_identity.rs`, `unchanged.rs`):** structural identity, the canonical form's fixed point,
  lossless merges, byte-identical JSON round trips of every library fixture, and pinned ids of
  operations that predate several results and windows.
- **Labelled calls (`tests/modes.rs`, `modes_outputs.rs`)** and **composition (`tests/compose.rs`)**.
- **The machine (`tests/store*.rs`, `tests/step.rs`):**
  - registers, read-only registers, capacity in cells and bits, unset against unknown, integer and node addresses;
  - atomicity on every kind of failure, and 200 random sequences of batches against a separate reference model;
  - read-only views and nested windows, with zero or negative strides and lengths;
  - each instruction, ten kinds of failure that leave the store unchanged, budget and trace limits;
  - replay, including a tampered trace, and the text of instructions.
