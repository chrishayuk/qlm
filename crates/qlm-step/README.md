# qlm-step

Executes one instruction at a time over a `qlm-store`: atomically, within a caller-supplied
budget, and with a replayable trace.

- **Instructions:** `READ dst addr`, `WRITE target src`, `APPLY op dst args…`, `HALT`. Operands are
  registers or literal values. There is no jump, branch or loop: which instruction runs next is
  decided outside this crate, by acquired rules in a separate component.
- **Atomic:** a step reads, computes, then commits all its writes as one store batch. Any failure
  leaves the store unchanged, whether from the ALU (invalid, undetermined or resource), the store
  (read-only, unset, capacity), or a non-address.
- **Budget:** every executed step, failed ones included, uses one unit of the caller's
  `Budget { steps }` and is recorded. A step refused because the budget is spent or the machine has
  halted is not executed: it reads nothing, uses nothing and isn't recorded.
- **Trace memory:** bounded by the caller's `Budget { trace_bits }`. Each record's size
  (`record_bits`) is computed before the step commits. A step whose record wouldn't fit is refused
  (`TraceFull`) without executing, using step budget or being recorded. `Machine::take_trace`
  drains the trace and frees the space.
- **Parsing:** takes caller-supplied `ParseLimits` (maximum literal length, checked before any
  arithmetic).
- **Trace:** each step records its instruction, every value read, its writes and its outcome.
  `replay` re-executes a trace from its initial state and reports the first step that differs. A
  segment drained by `take_trace` replays from the store as it was when its first step began.
- **Text:** canonical forms for instructions (`APPLY MUL r0 r0 r1`, `WRITE [r1] #-7/3`), trace lines
  and state snapshots, versioned by `TEXT_FORMAT`. Non-canonical instruction text is rejected.

## Tests (`cargo test -p qlm-step`)

- the semantics of each instruction;
- ten kinds of failure, each leaving the store byte-for-byte unchanged with a typed error;
- budget accounting;
- a loop driven from the test (factorial of 60) that is exact and gives identical traces and
  snapshots on two runs;
- replay, including detection of a tampered trace and replay of failed steps;
- instruction text round-trips, with rejection of non-canonical text;
- canonical snapshots.
