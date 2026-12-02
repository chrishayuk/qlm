# qlm-program

Acquired programs as data. This crate holds what an acquired program IS: its representation
(`graph`: program graphs, the single representation used for acquisition), its executable rule
form and executor (`rules`), and, to come, register binding, composition and the library of
acquired programs. How programs are ACQUIRED is `qlm-synth`. (Formerly `qlm-rule`.)

## Rules

Executes acquired rules over a `qlm-step` machine. The rules are data, loaded from text written by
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
- **Unit tests:**
  - a loop written as rules, exact at lengths 0 to 1,000;
  - budget stopping;
  - no-rule and ambiguity as errors;
  - undecidable comparisons and missing registers;
  - order-independence of tests (review regression);
  - an ALU failure inside an instruction;
  - `verify_run` detecting a changed rule set and a forged selection;
  - rule text round-trip and rejection of malformed lines.
