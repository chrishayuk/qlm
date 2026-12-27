# A supplied program as the occurrence read

The occurrence read can hold programs as its policy. The policy holds one or more members. Each names one operation of
the checkpoint's capability library by content id, with its own symbols and limits. Each operation reads the document's
Tokens in the order the graph gives them, and decides the next word, the end, or that it declines. The row is one
mixture of the members' decisions over the row below, with weights that can be fitted. The binary knows no program:
another ability is another capability in the model.

This is machinery. The programs used to qualify it were written by hand. **The members are supplied; only the weights
are fitted.** Nothing here acquires a program, and no delivered model has this form.

## Declaration

`config.occurrence_read`, version 6, format 3 only, with `occurrence-read/1` and `capabilities/1` required. Version 4,
the single-program form, is refused: there is no compatibility path.

| Field | Meaning |
|---|---|
| `members` | 1 to 16 members, each `{capability, symbols, limits}`. Two identical members are refused |
| `members[i].capability` | content id of the operation in `config.capabilities` |
| `members[i].symbols` | the words the program names, in the order of its symbols |
| `members[i].limits` | bits of a result, of one operation's work, of the frame and of the trace |
| `weights.lambda` | the members' part of the mass when every member decides, in (0, 1), as a decimal string |
| `weights.shares` | one share `pi_i` per member, at least 0 and summing to 1, as decimal strings |
| `text`, `width`, `max_tokens` | as in the other forms. At most 512 Tokens |

```json
{"version": 6, "text": "document/1", "width": 12, "max_tokens": 512,
 "members": [{"capability": "3a9a…", "symbols": [".", "|", "gave"], "limits": {"result_bits": 4096, …}}],
 "weights": {"lambda": "0.875", "shares": ["1.0"]}}
```

The section's provenance says where the weights came from: `"weights": "supplied"` for the migrated fixtures, and the
fit's record (below) for fitted ones.

Each operation has one argument, the number of Tokens, and two results, an outcome and a symbol. It is flat, declares
read-only memory and carries its own step allowance. It runs through `qlm_program::exec::Projection`, the checked
executor that scoped graph calls use.

| Contract | Behaviour |
|---|---|
| Binding | Cell `i` is the symbol of the `i`th Token by the graph's order links. Positions never stand for node ids |
| Identity | A symbol stands for a form node. Declared words take `1..=k`. Each other word takes the next number where it first occurs, whatever the allocation order |
| New words | A prompt's own words get rows before the session opens, as for the rule form |
| Decision | Outcome 1 with a symbol decides its word. Outcome 0 with symbol 0 decides END. Outcome 2 with symbol 0 abstains: the program ran and declined. Any other pair is refused |
| Abstention | A declined decision, or a demand for an occurrence without identity (no form, a detached form, a sentence end). The member's share stays with the row below |
| Independence | A member's decision is a function of its capability, symbols and limits and of the Tokens it read. No member sees the row below or another member's decision |
| Mixing | `(1 - lambda S) base + lambda sum_i pi_i [w = d_i]` over the members that decided, `S` the sum of their shares, through the shared proposal and selection. Members that decide one word add their shares for it first. When every member abstains the row is the row below, and the evidence says so |
| Refusal | A cell outside the document, a spent limit or budget, the caller's cancellation, an arithmetic or execution failure, an undeclared pair, or a decided word without a row refuses the prediction. The base row never replaces it. A capability id that does not resolve, or two identical members, are refused when the checkpoint is loaded |
| Evidence | Per member: capability id, share, outcome, word or abstention reason, every occurrence with its symbol, the demands in order, steps and the instruction trace. Then `lambda`, the summed share of the deciding members and each decided word's summed share |
| Replay | The session's own replay check covers it |
| Memory | Every member's trace that its limits allow is charged as held memory, 64 bits to a value, before the session opens |
| Cancellation | The caller is asked before every step through the reads' shared meter. A stopped run gives no row |
| Identity | A policy cannot be edited once made. Its content id covers the declaration, the weights and the rows each member's symbols stand for |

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

## Fitted weights

`qlm_block::fit::programs` fits `lambda` and the shares by EM over the positions of fit documents, given a checkpoint
whose composition ends in a program read. It does not change a member.

- **Population.** Every position with a Token before it: each word after the first, then the end. Each prefix is bound
  as `qlm run` binds a prompt, and the row the program read receives is observed in a session of the parent's
  composition. A word the prefix has not met is the residual class. The members' decisions are computed once per
  position and reused by every iteration.
- **EM.** A source is drawn: the row below with `1 - lambda`, member `i` with `lambda pi_i`; a member that abstains
  gives the row below. This is the read's own row. E step: responsibilities from the frozen base probability and the
  decisions. M step in closed form. It starts from `lambda = 1/2` and equal shares, and stops at the caller's tolerance
  on the mean log likelihood or at the iteration limit, saying which. The likelihood is concave in the members'
  weights, so the fit is never worse than the read switched off on the fit documents.
- **Contract.** Disjoint fit and check documents; caller-supplied `positions`, `iterations` and `tolerance` with no
  defaults; cancellation; the control with the read off on both; refusal of a non-finite result and of weights at the
  boundary (`lambda` 0 or 1).
- **Record.** The fitted read is written by `Fitted::save` through `write_native`, with the section provenance
  `{"members": "supplied", "weights": "fitted", "parent", "sources": [fit and check documents' sha256], "limits",
  "fit": {criterion, iterations, log likelihood and control on fit and check, positions}}`. The entry point is the
  `program_read example` route; `qlm fit` has no task for it yet.

`crates/qlm-cli/tests/program_mixture.rs` fits two supplied programs on the `sentences` fixture: its own program and a
follower (the word after the first earlier use of the last word). The documents are the 78 frozen cases, prompt and
recorded words; every third is a check document (26 documents, 1,924 positions; 52 and 3,969 to fit). Bits per
position on the check documents:

| Read | lambda | shares | Check bits | Fit bits |
|---|---:|---|---:|---:|
| row below alone (read off) | | | 19.733 | 19.945 |
| sentences program alone | 0.145 | 1 | 18.128 | 18.235 |
| follower alone | 0.124 | 1 | 18.655 | 18.636 |
| both | 0.231 | 0.552, 0.448 | **17.076** | 16.973 |

Both members decide at every position, so no abstention enters these numbers. The row below is the fixture's spelling
prior, so the absolute bits are large; the comparison is between reads over the same row. The sentences program's
supplied weight was 0.875, which is right after the prompt but not inside the document, where it is mostly wrong:
fitted over whole documents it gets 0.145. The fitted model was saved, loaded cold twice by `qlm run` with identical
answers, and redirecting the follower to a program that declines moved exactly the follower's share back to the row
below, for every word of the row at the next word of each of the 26 check prompts.

## Limits

- A program can now decline (outcome 2), and its share then stays with the row below. The research programs were not
  rewritten: they still halt at one label both when they finish and when they give up, so for them END does not say
  why. Their weight is no longer fixed above one half: a fitted `lambda` says how much END is worth (DB-78).
- Each member is one flat program. It cannot call another capability.
- Every member runs again from its start for every word, and a fit runs each once more beside the session's own read.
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
