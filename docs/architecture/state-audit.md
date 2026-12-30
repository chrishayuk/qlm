# What QLM keeps, and what decides

Foundation 1A, section 6. Read from the code of 30 December 2026 on `engine/foundation-audit`, not from earlier
registers. It covers what a saved model holds, what a session keeps, and what the code decides without the model saying
so. Rows of the [implementation inventory](graph-implementations.md) are not repeated here.

| Class | Meaning | What follows |
|---|---|---|
| A | Necessary numbers | Kept |
| B | State that the graph owns | Kept |
| C | Derived, to be faster | Needs a reason and a rule for when it is out of date |
| D | Duplicated or unnecessary | Removed in Foundation 1A |
| E | A scientific choice that nothing states | Recorded for later work |
| F | Missing in Knotrail | [Requested upstream](remediation-0101.md#upstream-gaps) |

## A saved model

Every part below is in the Knotrail revision and nowhere else. A reader refuses a part it needs and does not find, and a
part that nobody reads. An edit of each, and its exact restoration, is tested in `crates/qlm-block/tests/saved`.

| Part | Learned or supplied | Used by | Class |
|---|---|---|---|
| Words, their order, END | counted from the text | every read | B |
| Embeddings, read values, address keys, relevance, query bands, readout | learned | the base model | A |
| Exact memory: contexts and counts | counted | the exact stage | A. A count relates a context to a word. As a use of its own it would need about four times the space ([persistence](persistence.md)) |
| Key-value memory | learned | the base model | A |
| Reuse, clause and selected reads: weights | learned | their stages, over links between occurrences on the document's graph | A |
| Rules read, program read: which word a rule waits for, which program runs | acquired or supplied | the occurrence stage | B: each is a use of that word's or program's node |
| Slots, spelling: counts and settings | learned, with supplied settings | their stages | A |
| Numeric read: gate, address table, templates, lexicon, answers | learned, with a supplied lexicon | the numeric stage | A. Its operations are uses of program nodes, so B |
| Copy and evidence steps | learned | their steps | A |
| Programs, their calls, contracts and address | acquired | invocation | B |
| Order of the stages, places of the steps | supplied | the composition | B |
| Provenance | recorded | nobody's answer depends on it | B |

**A fit command exists** for the base model, the exact memory, the reuse, clause and selected reads and the rules read
(`qlm fit`, `qlm acquire`). For slots, spelling, the numeric read, the copy step and the evidence step there is none yet
(DB-96).

## A session

| State | Class | Where the truth is, and when the copy is dropped |
|---|---|---|
| The document's graph (`Document`, `state::Graph`) | B | It is the truth |
| The committed transitions and the caller's edits (`log`, `graph_edits`) | B | A session is rebuilt from them, and the rebuilt graph must be equal |
| `epochs` | B | How node ids carry across reconstructions |
| The next distribution (`cache`, `kept`, `extended`, `Session::pending`) | C | Computed from the graph and the model. Dropped at the next word and at every edit |
| Log-probabilities of the words scored (`history`) | record | Said once and never read by a prediction |
| Value traces, step costs, read log, writes of the last word | record | Reports. The graph holds the offers and marks themselves |
| The numeric read's policy object | C | Starts from the saved policy. Replay starts it again |
| `pushed`, `word_origin`, `word_stated`, `word_any_origin`, `spelling` | B | The word in progress. Restored with the session when a request fails |
| Bound steps of a composition (`numeric_read`, `exact_mix`, `slot_step`, `spell_step`) | C | Built once from the model, which does not change |
| The set of supplied operations (`quantity/supplied.rs`) | C | One per process. Built from the engine's own operations, each named by its content id |

No other state outlives a call: the crate has no other static or thread-local value, except two empty lists and a counter in tests.

## Removed by this audit (D)

| What | Why it could go |
|---|---|
| `SuppliedSet::id` and `ops` | Only tests read them. The test now computes the same pinned hash itself |
| A note in the Python session that `story_diagnostics` would fold into another surface by 23 December | The date has passed and no such surface exists. The method is a diagnostic with callers |

## Still open (D)

The code marks these itself, with a condition for their deletion.

| What | Its condition | Now |
|---|---|---|
| `NUMERIC_READ_MAX_EXPANSIONS`: the search limit of a numeric read, fixed in code | The next saved form of the read states it | **Met.** The saved form was replaced and the constant stayed. Reaching the limit is refused, so no answer is cut short in silence |
| `min_lam` of the counted gate and of the address table: hashed into the step's identity, never used to decide | The models in use are saved without them | Open. Of the kept models, only the stand-in for `97cd2d6f` has a numeric read |

Both change the saved form of the numeric read. They belong in one change with the first row of the next table, so that
the kept model is published again only once.

## Choices that nothing states (E)

These are recorded, not changed: another value would give other answers.

| Choice | Where |
|---|---|
| How a read opens, its floor, what an empty read does and how its share is scaled, for the copy, value, answer, spelled-value and slot reads. `SLOT_FLOOR` is one of these values. The list is in [`cycle/selection.rs`](../../crates/qlm-block/src/cycle/selection.rs) | in code, by family |
| The spelling prior of `qlm acquire`: half the mass to counts, a quarter to END, a quarter to spellings, and nine bits for each byte | `occurrence/lexicon.rs` |
| The description lengths, by which `qlm acquire` prefers a shorter rule | `fit/occurrence.rs` |
| The space of rules it can find: eight distances, four weights, three words back | `occurrence/mod.rs` |
| Five kinds of the newest word: start, end, spelled, number, word | `compose/numeric_step/address.rs` |
| Where a sentence ends and where spaces go, by the named policy `sentences/1` | `spell/text.rs`. The model names the policy |
| The kinds of stage that a composition can have, and which may stand beside which | `sections/stage.rs` |

A part's meaning name pins these choices: the same name must give the same answers (`tests/saved/meanings.rs`, on eleven
small models). So they can not change unnoticed there, but a reader of the model can not see them.

DB-14, DB-15 and DB-16 stay open as [scientific debt](status.md#debt-burndown-register).

## The three registers, reconciled

| Register | Open before | Open now | Why |
|---|---:|---:|---|
| Behavioural obligations, [43 at the start](completion.md) | 36 | 32 | B2.4, B3.2, B4.4 and B5.5 were deleted on 26 and 27 December, and one page still counted them. The code, the [dependency panel](hidden-dependencies.md) and its checker agree. B5.9 looks met as well, and waits for Guardian |
| Graph implementations, [71 at the start](graph-implementations.md) | 45 | 45 | No change |
| [Debt register](status.md#debt-burndown-register) | | | The entry points of DB-87 are gone (K-38). Its three capabilities wait for the owner |

A deleted structure is not a retired policy. The four obligations retired because their mechanism, with its policy, is
gone.
