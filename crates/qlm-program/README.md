# qlm-program

Acquired programs as data. This crate holds what an acquired program IS. How programs are
ACQUIRED is `qlm-synth`. (Formerly `qlm-rule`.)

## Modules

- `graph`: program graphs, the single representation used for acquisition. A graph may call
  operations (programs acquired earlier, promoted to one action `dsts := L(args)`), optionally
  through a read-only window onto the caller's memory.
- `rules`: the executable rule form and its executor (`rules::run`, `rules::verify_run`), below.
- `exec`: exact execution of any graph, calls included. `exec::call_traced` is the same call with
  its machine's step records kept within a caller-supplied trace bound; `exec::caller_memory` builds
  the memory a top-level call may read, so operations that read memory can be traced too.
- `compose`: a relabelled copy of one graph placed inside another.
- `capability`: content-addressed identity (`Id`, the SHA-256 of the canonical form) and the
  `Library` of operations, which merges without loss. `capability::json` is the one canonical JSON
  store form of a library and of the programs and operations in it; `qlm-synth` re-exports it, and
  the checkpoint section `capabilities/1` is that form.
- `modes`: labelled calls (supplied, acquired, verified, unverified native); a call no allowed mode
  can serve is refused and counted.
- `effect`: capabilities whose output is a change of state (per role `Keep`, `Unknown` or `Set` by a
  program, or a read-only query), read from one snapshot, content-addressed with their programs.
- `template`: what a cycle derivation applied, to what (capabilities, effects or distribution steps by
  content id, operands relative to the derivation), with order-free content identity and a JSON
  form. Data only: `qlm_block::cycle` writes templates, and `qlm_synth::compose::from_template`
  compiles an invoke-only one into a program.

## Rules (`rules`)

Executes acquired rules over the machine of `src/step`. The rules are data, loaded from text written by
a learner. This crate contains no task-specific or algorithm-specific code.

```
IF <label> [<a> <rel> <b>]... THEN <instruction> GOTO <label>
```

- **Rules:** a rule matches a control label and comparisons (`<`, `=`, `>`, evaluated by the ALU),
  then runs one instruction and moves to the next label.
  - Loops are cycles of labels, branches are rules sharing a label, and termination is a rule
    whose instruction is `HALT`.
  - None of these is a construct of the executor.
- **Matching:** every test of every rule with the current label is evaluated before choosing, so
  the outcome doesn't depend on the order of tests within a rule. Comparisons use the machine's own
  ALU and limits.
- **Replay of choices:** each choice is logged (`Selection`: step, label, rule, register values
  read). `verify_run` re-executes a run and checks the choices as well as the machine trace and the
  result.
- **Errors:** exactly one rule must match at each step.
  - No match is `NoRule` and several are `Ambiguous`. The executor never guesses.
  - A comparison the ALU can't decide (an unknown, a non-number) is `Test`; a comparison reading a
    missing register is `TestRead`. Both carry the label and the rule.
  - The machine's budget and atomicity apply to every instruction.

## Tests (`cargo test -p qlm-program`)

- **ENGINE-PARITY-001 (`tests/parity.rs`):** the rule sets MID-COMPUTE-001 induced in Python
  (`q-lm/mid/compute_rules.py`, exported by `q-lm/mid/export_rust_parity.py`) are run on the same
  720 test problems.
  - Every Python outcome is reproduced: 648 halted runs (answer and step count) and 72 failures,
    the list-maximum rules' missing cells, at the same step.
  - Every intermediate register state is reproduced: 94,452 states, compared by checksum, under
    bounded ALU limits. Failure kinds are matched exhaustively.
  - Nothing was re-learned or corrected for the port.
- **ENGINE-PARITY-002 (`tests/parity_io.rs`):** 29 programs acquired in Python from input/output
  examples alone (q-lm MID-COMPUTE-004 and -007: multiplication from addition, list sum, list
  maximum, pointer chasing, GCD, triangular numbers, n², 2^n and three formulas), exported by
  `q-lm/mid/export_rust_c004.py`, run on their reported test problems (1,640, inputs up to 10^12,
  values up to 2^200).
  - Every outcome is reproduced: 1,639 halted runs (answer and action count; all answers correct)
    and one budget exhaustion (the acquired GCD at 10^12, as reported in Python).
  - Every intermediate register state is reproduced (597,329, by checksum), and `verify_run`
    accepts every recorded run.
  - Mutating one acquired rule makes the test fail.
- **Program graphs (`tests/graph.rs`):** a graph's rule form executes; an empty cell is `NoRule`,
  never a guess; structural defects are reported.
- **Execution and calls (`tests/exec.rs`, `outputs.rs`, `window.rs`, `window_nesting.rs`):** the
  same trace as the rule executor on graphs without calls; nested calls, several results, windows.
- **Traced calls (`tests/exec_traced.rs`, `exec_traced_memory.rs`):** a traced call equals the
  untraced one, with or without caller memory; replay reproduces the final store.
- **Identity and libraries (`tests/capability.rs`, `capability_json.rs`, `canonical_settle.rs`,
  `interface_identity.rs`, `unchanged.rs`):** structural identity, the canonical form's fixed point,
  lossless merges, byte-identical JSON round trips of every library fixture, and pinned ids of
  operations that predate several results and windows.
- **Labelled calls (`tests/modes.rs`, `modes_outputs.rs`)** and **composition (`tests/compose.rs`)**.
- **Unit tests:**
  - a loop written as rules, exact at lengths 0 to 1,000;
  - budget stopping;
  - no-rule and ambiguity as errors;
  - undecidable comparisons and missing registers;
  - order-independence of tests (review regression);
  - an ALU failure inside an instruction;
  - `verify_run` detecting a changed rule set and a forged selection;
  - rule text round-trip and rejection of malformed lines.
- **The machine (`tests/store*.rs`, `tests/step.rs`):**
  - registers, read-only registers, capacity in cells and bits, unset against unknown, integer and node addresses;
  - atomicity on every kind of failure, and 200 random sequences of batches against a separate reference model;
  - read-only views and nested windows, with zero or negative strides and lengths;
  - each instruction, ten kinds of failure that leave the store unchanged, budget and trace limits;
  - replay, including a tampered trace, and canonical text for instructions and snapshots.
