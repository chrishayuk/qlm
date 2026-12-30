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
| `min_lam` of the counted gate and of the address table: hashed into the step's identity, never used to decide | The models in use are saved without them | Open. Of the kept models, only `97cd2d6f` (its learned slots, spelling and numeric read over a base nobody fitted) has a numeric read |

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

## Against the graph-native directive

On 30 December the owner said that the graph-native form comes first, and that lower predictive quality is acceptable
when a shortcut is removed on purpose and the loss is measured. These were proposals for the owner, who decided on them the same day (below).

Of the kept models, only `97cd2d6f` runs a numeric read or slots: its learned slots, spelling and numeric read, over a
base nobody fitted. So rows 1 to 4 retire learned behaviour, not unused code. They cost nothing on the delivered composed
models, which have none of these parts. Their loss on ordinary text can only be measured on a model fitted by the
commands that DB-96 asks for, because the base under `97cd2d6f`'s learned parts is not a fitted one.

| # | Mechanism | What is wrong with it | A graph-native form now | Proposal |
|---|---|---|---|---|
| 1 | The numeric gate (DB-15, LI-5) | Keyed by the last two words and the question's words | Only an address table keyed on counts and the kind of word (R, Q, P, K). Its word classes (c1, c2) are a word key too, and no command fits its cells | Waits for DB-96. Each read takes its weight from a word-keyed gate or from an address table. With neither, nothing decides when a computed number is said: removing the gates stops the numeric read until a fitted table exists |
| 2 | The scorer's dense term and its role flags (DB-14, LI-3, LI-4) | A mean of word vectors pools the operands of one sentence. Four flags compare strings rebuilt from the text: `UnitIsQuestionUnit`, `SubjectIsEntity`, `SubjectIsNamedEntity` and `SameSubject`. `InQuestion`, `SameSentence` and `InOrder` compare positions and records, and stay | None: role paths need a writer of holders and units (LI-2) | Retire both, and record what is lost |
| 2b | The scorer's hashed keys (`quantity/scorer/mod.rs`, CRC-32 modulo `buckets`) | Two features can share one weight, and afterwards nothing tells them apart. Not in any register before this page | One weight per declared feature, which needs a new fit | Retire the hashing with the next fit of the scorer |
| 3 | The comparison's class (DB-16, LI-6) | Works the class out again by cosine and drops the stored `slot/<class>` edge | No. The stored class is itself written from a table by word (`slot_of`). Reading it removes the second classification only | Consolidate: compare on the stored class. A declared move, not an equivalence: answers change wherever the cosine and the stored class disagree |
| 4 | The slot read's continuation (DB-16, LI-7) | Counts keyed by context words, not by the node read | None without a new fit | Retire |
| 5 | The exact memory | A count model over word contexts, beside the graph's reads, in every kept model | None in 1A | Measure its worth on held-out stories, then the owner decides |
| 6 | The policies kept for parity (`cycle/selection.rs`) | Selection fixed in code | Stated in the saved model, under a new meaning name | Replace. With the numeric read's search limit and the unused `min_lam` |
| 7 | One run per form in the reuse read (LI-10) | Keeps the longest run and drops the other witnesses | A run per witness, which needs new learning | Measure, then decide in 1B |
| 8 | Slot reads and edits by word (LI-1a, LI-1b) | A unique label stands in for the Entity | Name the occurrence or the Entity | Retire the forms by word. Their callers: the `SlotSet`, `SlotMove` and `SlotClear` edit requests, which name the entity by word (`compose/edit_request.rs`, `compose/slot_edit.rs`), their names in the graph edit record (`compose/graph_edit.rs`), the Python classes of the same names (`qlm-python/src/compose_edit_requests.rs`, exported by `qlm.observe`) and `python/tests/test_graph_view.py`. No CLI command or Workbench code sends them. Each caller moves to an Entity or occurrence id |
| 9 | The new-word prior and the space of rules of `qlm acquire` | Constants in code | Stated in the saved model | State them |

An address table keyed on R, Q, P and K chooses by counts and by the kind of the newest word. It does not choose by the
relation between the question and a quantity. It removes the word key, but it is not learned navigation.

**The owner's three groups:**

| Group | Rows |
|---|---|
| Can go now, and no kept model loses an answer | 6 and 9 (the policies and constants become model data: step ids change, answers do not, and `97cd2d6f` is published again), 8 (no kept model edits by word, but the Rust and Python edit requests by word change) |
| Can go now, contribution not measured | 2, 3 and 4, which only `97cd2d6f` runs: learned slots, spelling and numeric read over a base nobody fitted. 5 can be measured now on all six kept models, and should be before any decision: on texts fixed in advance and kept apart from every text a model was fitted on, with the loss with and without the memory for each of the six |
| Waits for DB-96 or for 1B | 1, 2b (a new fit of the scorer) and 7 |

**The owner's decision, 30 December.** Items 2, 3, 4, 6, 8 and 9 are authorised, one PR each, through the usual review.
Item 3 is recorded as consolidation, not as learned classification. Item 5 is to be ablated on unseen stories, with a
recommendation before any deletion. Item 1 waits for DB-96. Items 2b and 7 wait for more investigation. Each PR reports
six things separately: engineering deleted, scientific policy retired, policy made explicit but still supplied, implicit
knowledge remaining, measured change, and unmeasured risk. When this page was written none of them had been carried out.

A retirement is its own change, with a new recorded baseline that replays exactly in a new process. DB-14 to DB-16
close through learned navigation, so retiring them in 1A needs new exit conditions: the mechanism is deleted, its loss
measured on a natively fitted model, and the capability recorded as lost. A removal before DB-96 says "contribution not
measured", and the choice is the owner's.
