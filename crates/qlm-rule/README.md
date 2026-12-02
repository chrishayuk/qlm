# qlm-rule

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
- **Errors:** exactly one rule must match at each step.
  - No match is `NoRule` and several are `Ambiguous`. The executor never guesses.
  - A comparison the ALU can't decide (an unknown, a non-number) is reported.
  - The machine's budget and atomicity apply to every instruction.

## Tests (`cargo test -p qlm-rule`)

- **ENGINE-PARITY-001 (`tests/parity.rs`):** the rule sets MID-COMPUTE-001 induced in Python
  (`q-lm/mid/compute_rules.py`, exported by `q-lm/mid/export_rust_parity.py`) are run on the same
  720 test problems.
  - Every Python outcome is reproduced: 648 halted runs (answer and step count) and 72 failures,
    the list-maximum rules' missing cells, at the same step.
  - Nothing was re-learned or corrected for the port.
- **Unit tests:**
  - a loop written as rules, exact at lengths 0 to 1,000;
  - budget stopping;
  - no-rule and ambiguity as errors;
  - undecidable comparisons;
  - rule text round-trip and rejection of malformed lines.
