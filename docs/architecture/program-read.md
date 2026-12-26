# A supplied program as the occurrence read

The occurrence read can hold a program as its policy. The policy names one operation of the checkpoint's capability
library by content id. The operation reads the document's Tokens in the order the graph gives them, and decides the
next word or the end. The binary knows no program: another ability is another capability in the model.

This is machinery. The programs used to qualify it were written by hand. Nothing here was trained, fitted or acquired,
and no delivered model has this form.

## Declaration

`config.occurrence_read`, version 4, format 3 only, with `occurrence-read/1` and `capabilities/1` required.

| Field | Meaning |
|---|---|
| `capability` | content id of the operation in `config.capabilities` |
| `symbols` | the words the program names, in the order of its symbols |
| `weight` | share of the mass the decided word takes over the row below. More than one half |
| `limits` | bits of a result, of one operation's work, of the frame and of the trace |
| `text`, `width`, `max_tokens` | as in the other forms. At most 512 Tokens |

The operation has one argument, the number of Tokens, and two results, an outcome and a symbol. It is flat, declares
read-only memory and carries its own step allowance. It runs through `qlm_program::exec::Projection`, the checked
executor that scoped graph calls use.

| Contract | Behaviour |
|---|---|
| Binding | Cell `i` is the symbol of the `i`th Token by the graph's order links. Positions never stand for node ids |
| Identity | A symbol stands for a form node. Declared words take `1..=k`. Each other word takes the next number where it first occurs, whatever the allocation order |
| New words | A prompt's own words get rows before the session opens, as for the rule form |
| Commitment | Outcome 1 with a symbol commits its word. Outcome 0 with symbol 0 commits END. Any other pair is refused. The committed word is the most likely in the row, or the prediction is refused |
| Refusal | A demanded occurrence without identity, a sentence end, a cell outside the document, a spent budget or an arithmetic failure refuses the prediction. The base row never replaces it |
| Evidence | Capability id, outcome, word, every occurrence with its symbol, the demands in order, steps and the instruction trace |
| Replay | The session's own replay check covers it |
| Memory | The trace a policy allows is charged as held memory, 64 bits to a value, before the session opens |
| Cancellation | The caller is asked before every step through the reads' shared meter. A stopped run gives no row |
| Identity | A policy cannot be edited once made. Its content id covers the declaration and the rows its symbols stand for |

A library is admitted only with a read of this form. It may hold operations that the read does not name, as any library
may: they are data under their own ids, and nothing runs them. A library that no read uses stays refused in format 3. Section version 25, the research form with the program embedded
as rules, stays refused.

## From rules to a capability

`qlm_program::lower` turns a rule set into one operation, or refuses it. It is the inverse of
`ProgramGraph::to_rules`. The example below reads a research checkpoint and writes a separate native copy that records
its source.

```sh
cargo run --release -p qlm-block --example program_read -- SOURCE OUT 2026-12-26T00:00:00Z
target/release/qlm run OUT --max-tokens 512
```

## Qualification

Migrated copies of LARQL's frozen research checkpoints ran through `qlm run`. The comparison is the generated words
against the recorded ones.

| Population | Exact |
|---|---:|
| NATIVE-014 sentences | 78/78 |
| NATIVE-015 commitment | 164/164 |
| NATIVE-017 forced prefixes | 120/120 |
| NATIVE-017 formats | 132/132 |
| NATIVE-017 brief, long and backward | 36/36 |
| NATIVE-018 names | 384/384 |
| NATIVE-018 serial | 384/384 |
| NATIVE-019 roles | 256/256 |
| NATIVE-019 stress and external controls, where the recorded output is empty | 104/104 |

Agreement is with the recorded output, not with an independent answer. The 78 sentences are regression cases and
include a known failure of the source program. The roles and names also match their separately stated answers.

Every population except NATIVE-018 serial also ran twice with distributions. Those runs were identical and replayed
exactly. The controls show that the copies decline where the originals did. They do not show recognised uncertainty.
The original checkpoints were run too, and `qlm run` refuses them.

The sentences and roles are permanent tests in `crates/qlm-cli/tests/program_read.rs`. The role panel asks one unchanged
model for the giver or the recipient, by time and key.

## Limits

- END does not say why. The research programs halt at one label both when they finish and when they give up. A program
  that gives up therefore ends the document with more than half the mass. No delivered model may use this form until a
  third outcome refuses instead (DB-78).
- A read has one flat program. It cannot call another capability.
- The program runs again from its start for every word.
- The engine admits at most 512 Tokens and 131,072 steps.
- No search produces this form. [NATIVE-016's bound](https://github.com/chrishayuk/larql/tree/main/research/computational-structure/native-016)
  shows the copy learner cannot express these decisions.

### Symbol lookup and memory

Binding checks the immutable declaration and derives a row-to-symbol table from the ordered
vocabulary rows. A zero entry leaves assignment to first occurrence. The two directions each
charge one held value per pair of u32 entries, rounding each allocation up separately.
Only the ordered rows affect content identity. Prediction checks the input width and uses a
direct lookup per distinct form. The numeric trace stays in executor form until evidence
is requested. Formatting evidence consumes those records in order.
