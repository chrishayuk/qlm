# Model and identity

This page covers the default `qlm-foundation/2` learner. See [tokenization](tokenization.md) for the opt-in lexical candidate, its separate graph schema and limits.

A model path names a Knotrail repository. Preserve the database and all companion packs together. The branch is `foundation`. Lowercase 64-character commit pins identify immutable revisions. An explicit pin reopens that historical revision or fails. This isolated [native storage prototype](../scripts/qualify/native-foundation/README.md) reads only format 3. Format 2 remains on main at `5d0161a4`. Use the [previous engine](https://github.com/chrishayuk/qlm/tree/5d0161a48ac21c2092b014fef49d4ab4594c7415) with its original repositories.

## Inspect a revision

Foundation's `Model::inspect_at` returns a bounded projection of records reachable from plan 4 at the requested pin. Each entry contains its label, ordered reads and decoded value. Story records expose byte length and digest. The projection has no write path back into the learner.

| Record | Meaning |
|---|---|
| 1, 1000 onward | Format 3 and ordered individual Story nodes with literal UTF-8 text |
| 4 | Ordered plan of two or three execution records, including inactive candidates |
| 5–8 | First-address training rule, trainer version, discovery and qualification splits linked to observations |
| 9 when needed | Suspended standing records for withdrawn definitions outside the current plan |
| Definition | Address (lag and operation) with its prefix definition as the optional input |
| Evidence | Training rule, split, scores, counts and, for extensions, scored offers and parent execution |
| Qualified, Promoted, Standing | Separate decisions on evidence, admission and current permission |
| Execute | Ordered reads of definition, qualification, promotion, standing, allocation or interpolation, then parent execution if present |
| SelectAllocation | Gate, proposed allocation and fallback. Each allocation names background, pooling, local evidence and interpolation records |

Knotrail stores counts, split bounds, lag and operation as unsigned numbers, gains and weights as floating-point values, and permissions as booleans. Inspection converts them into the public report shape. Reopening reads the typed graph directly.

Evaluate the plan in order. An Execute record requires all three permission flags and any parent execution. The direct computation must be available. Its allocation gate selects the proposed branch when accepted and the fallback otherwise. Every extension reads its own interpolation coefficient. Rust implements these operations, validates the declared links and prepares the numerical view. Deleting the view and reopening reconstructs it entirely from the pinned graph.

The definition ID encodes the ordered prefix of address pairs. The same program retains its ID across refits, including after a shorter intervening plan. Evidence and standing always need a revision pin. The public prediction's 101–103 and 201–203 fields remain ordinal aliases within the plan. Use the corresponding Execute inputs to resolve durable definition and qualification IDs. The fitted rule's `active` field records qualification. The executed stages report effective use.

## Changes and lifetimes

`Model::revise` edits one supported flag or scalar in a fresh commit. It rejects a stale model, unchanged values, unsupported IDs, invalid coefficients and exhausted budgets. The existing `set_authority` operation addresses the second standing record. Withdrawing the third leaves the second usable. Withdrawing the second blocks the third through its dependency. Restoring the changed field restores graph content under a new pin.

Append fits again from retained observations. It replaces qualification, promotion and allocation, removes stale evidence and retains explicit standing withdrawals by definition, including up to 256 dormant suspensions. The old graph stays available at its original commit. The saved evidence records selected settings and aggregate trial measurements. It cannot reconstruct every rejected coefficient or individual qualification trial without replaying the training rule.

An occurrence binds a revision, Story node, digest of its exact text, story ordinal, line and slot. The public field `block` now identifies one story at 1000 plus its zero-based ordinal. `locate` and `read_occurrence` distinguish equal tokens. `rebind` checks both source and destination stories and coordinates. Equal story content does not prove common ancestry. Prompt occurrences require the original text. Lexical tables, windows and postings are disposable.

These inspection and editing calls are Foundation operations. Runtime applications continue to use the public QLM API. A general per-witness edit and an application-facing plan browser remain outside this change.
