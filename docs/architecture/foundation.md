# Foundation scoreboard

Training stays frozen until every row below is met. This page is updated with each change that moves a row. Passing
tests alone do not complete it. Assessed on 26 December 2026 against b4923d56 and the change that adds this page.

**The foundation is not complete.**

| Measurement | Required | Now |
|---|---:|---|
| Unjustified independent graph implementations | 0 | Open. The [inventory](graph-implementations.md) lists 66 rows, 39 of them structural or shared candidates |
| Unjustified specialised execution paths | 0 | Open. The [completion register](completion.md) holds 37 obligations |
| Mandatory execution contract gaps | 0 | Open. See below |
| Silent computational fallbacks | 0 | Not established. The new program read has none. No audit covers every read |
| Research-specific production dispatch | 0 | None added. Section version 25 stays refused |
| Mandatory regression failures | 0 | Decided by CI at each head |
| Independent Guardian qualification | Passed | Pending |
| Integrated and verified on main | 100% | Pending |

## Can the graph change what the binary does?

Yes, for one flat program over a document's ordered words. `crates/qlm-cli/tests/program_read.rs` runs one binary over
two checkpoints that share a base model and vocabulary and differ in their capability. See the
[program read](program-read.md). The programs are supplied. Whether QLM can acquire one is a separate question.

## Execution contract

| Requirement | State |
|---|---|
| Ordered occurrences, new words, declared programs, output choice, budgets, provenance, replay | met for the program read |
| Nested invocation | open. The program read is flat, and scoped graph calls have their own bounded protocol |
| Finished against gave up | open. Both give END |
| Cancellation inside one prediction | met for the program read. Asked before every step |
| Numerical policy separate from fidelity | open. No type states memory layout, accumulation order and accepted tolerance apart from the computation |

## Readiness for acquisition

| Gate | State for the qualified programs |
|---|---|
| Representability | met. The library stores them as ordinary capabilities |
| Accessibility | met for words and their order. Roles, events and time are read from supplied sentence forms |
| Executability | met through `qlm run` |
| Acquirability | not met. No declared search space contains them |
| Applicability | not met. A program runs at every word of its model |
| Expressibility | met for generated text over a bounded prompt |

## What must finish before training resumes

1. The Knotrail retirements in the inventory, or a stated reason for each row that remains.
2. The open contract rows above.
3. An audit of fallbacks across all reads.
4. Independent reviews of architecture, information loss, causal behaviour, hidden dependencies and resources on the
   combined revision.

Production transformer integration and neural substitution can wait until after the foundation.
