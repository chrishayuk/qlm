# Remediation on Knotrail 0.10.1

The register of the programme that began on 29 December 2026: QLM moves to the released Knotrail 0.10.1, since 30
December 0.10.2 (K-19), and every mechanism that QLM kept because an earlier Knotrail lacked it is examined again. The
[boundary](knotrail.md) says who owns what, the [inventory](graph-implementations.md) names each graph implementation
and [status.md](status.md) keeps the debt rows. This page records what the programme changed and what it measured.
Renaming, wrapping or moving an implementation does not count as retiring it.

## Changes

| ID | Historical mechanism | Source | Why it was kept | Replacement | Blockers | Evidence | Removed | Performance | Status |
|---|---|---|---|---|---|---|---|---|---|
| K-1 | Knotrail pinned to a git revision (0.8.0, da17de7f) | `Cargo.toml` | 0.8.0 was adopted before its release | The crates.io release `=0.10.1`, default features off, and a check in CI | none | Every module that QLM uses has the same bytes in both versions | The git source | none expected | in review |
| K-19 | Knotrail 0.10.1 | `Cargo.toml` | It was the baseline of this programme until 30 December, when the owner moved it | The crates.io release `=0.10.2`, default features off | none | With no feature enabled, one item for Knotrail's own tests is the only source that differs. The 1,000 recorded predictions, warm and cold | The 0.10.1 pin | none expected | in review |
| K-2 | A walk over every node to find those of one kind, and a hand-kept count of Entities (DB-55) | `qlm-wgraph/src/state.rs`, `qlm-block/src/lexical.rs` | No index existed. The count was added to spare one of the walks | `knotrail::postings::Postings`, keyed by kind and by model object | none | Compared with a scan after 600 random writes, refusals and region closures | The scan, the counter and its restoration on undo | see [Measurements](#measurements) | in review |
| K-3 | The WG-001 lift prototype: a second graph model inside the working graph, with its own sparse features, two private value indexes, budgets, token passes and read-out (DB-72, E4) | `qlm-wgraph/src/{lift,ops,typed_features,bench_data}.rs`, most of `graph.rs` and `node.rs`; `qlm trace`, `qlm lift`; Python `Program`, `LiftTable`, `count_lift`, `Lift`, `LiftTyped` | It was the first model, kept for parity with `q-lm/v4/wgraph.py`. No checkpoint used it | none needed: a Token holds its word | none | The structural contracts its tests carried (successor, ids after regions, type-name capacity) stay as tests | The code, its data and its tests | see [Measurements](#measurements) | in review |
| K-4 | The signed log-linear decoder and its solver: Newton directions, damped and projected search, a pivoting solve (B4.5) | `qlm-wgraph/src/decoder.rs`, `descent/`, `qlm-python/src/decoder.rs` | An early readout, kept for parity | none: every fit uses L-BFGS with an Armijo search | none | The fits' own tests; no other caller existed | The decoder, three search rules and one linear solver | none: no production path ran it | in review |
| K-5 | Three ways to know the Token order: a private proof that any shared handle revoked for good (L01), and a full walk of the document in each of about six checks and reads of every word (DB-53) | `qlm-block/src/token_graph/order.rs`; every caller of `Graph::token_sequence` and `sentence_of` | The proof covered only a base session on its own graph. A composed session never had it | Partly `knotrail::chain`, which still decides every order that is not known | [U-1](#upstream-gaps) | Every single link removed, added or moved, a rolled back transaction and another type table, each against the walk. Debug builds repeat the walk at every read | The private proof, its revocation and its append check. **Consolidated, not retired:** one mark on the graph takes their place | see [Measurements](#measurements) | in review |
| K-6 | Addressing that no model used: `Same`, `HasValue`, `Follow`, `Back`, the score normaliser, bilinear and dense addresses, unused query, key, candidate, bias and kernel variants, and a second address contract | `qlm-wgraph/src/{address,policies,path,dense_address,dense}.rs`; Python `Graph.address_dense`, `read_dense`, `set_dense_transformed`, `apply_matrix`, `normalise` | Written ahead of a model that would need them, then reached only from Python and tests. `Back`, `read_dense` and `set_dense_transformed` had one engine caller each | Those three callers: copying scores its own places, the attention reads its rows in place, and the dense transform applies its matrix before one ordinary write. The rest needed nothing | none | Copy scores against the old path in all 5,040 orders of its edges (20,160 cases); 1,000 recorded predictions; the retired contracts' error cases stay as tests of their new owners | The code, one of two address contracts and the crate's use of `indexmap`. About 80 lines moved to the callers | none measured: no hot path changed | in review |
| K-7 | The crate `qlm-wgraph` and its interface: nine wrappers over edges, `successor`, `node_ref`, and its own copy of a column rename | `crates/qlm-wgraph` | QLM needed a graph engine before Knotrail existed, and its callers used its types | `linked::Outgoing` and `linked::Incoming`, lent directly to callers; `rows::rename_from` | [U-2](#upstream-gaps) for the aggregate that remains | 1,000 recorded predictions; the full Rust and Python suites; the crate's 62 contract tests now run against `qlm-block` | The crate, its wrappers and one hand-written rename. **Most of its code moved** and is not counted as retired | none expected: the same calls, one crate fewer | in review |
| K-8 | Machinery with no production caller: program search over behaviour rows and over subgoals, the read's record of its own writes, run repair and its stamped node, `log_share`, `is_own_result` and `first_pass_read` | `qlm-synth/src/{rows,subgoal}.rs`; `qlm-block/src/{state/runs,occurrence,compose,story}` | Written for experiments that ended, then kept by their own tests | none needed | none | 1,000 recorded predictions; the full Rust and Python suites | The code and the tests that only it used | none: no production path ran it | in review |
| K-9 | Python as a second writer of the working graph: node, edge, attribute and dense writers, a cycle driver, `invoke_step`, effect application and capability-node writers | `qlm-python/src/{cycle,invoke,graph_dense,quantity_graph}.rs`, most of `graph.rs`; `Graph::open_remaining_region` | Experiments drove the engine step by step from Python before Rust owned every step | A read-only copy of a session's graph | none | The full Rust and Python suites; 1,000 recorded predictions; each deleted Python test's contract has a Rust test | The bindings, and 11 allowances from the structural register. No Python code can make or change a graph | none: no production path ran it | in review |
| K-10 | Three crates for one executor: `qlm-store` (its registers and memory) and `qlm-step` (its instruction loop) beside `qlm-program` | `crates/qlm-store`, `crates/qlm-step` | They were built and tested one layer at a time | none needed | none | The full Rust and Python suites; 1,000 recorded predictions; the crates' own tests run unchanged against `qlm-program` | Two crate boundaries. **All of it was relocated**: 997 lines left the two crates and `qlm-program` grew by 991. The step's text identity `qlm-step/1` stays, because recorded programs carry it | none expected | in review |
| K-11 | Interfaces with no user: three readout objectives, the logarithmic decay form, a scoped cycle entry, and Python's forwarding of 60 or so moved, deprecated and retired names | `qlm-block/src/readout`, `qlm-block/src/story`, `qlm-block/src/cycle`, `qlm/__init__.py`, `qlm/transitional.py` | Callers written before each name moved | none needed | none | The full Rust and Python suites; 1,000 recorded predictions | 464 production lines, and the forwarding | none expected | in review |
| K-12 | Comparisons with research models that this engine refuses to load, the programs that built their fixtures, the Python parameters only they supplied, and Python's second way to write a checkpoint | `python/tests`, `python/research`, `bench/compose`, `scripts/qualify`, `qlm-python/src/{quantity,compare,address_table,capability,spell,slots,sections_write}.rs` | Parity evidence for candidates before format 3 | none needed | none | The comparisons still run at `4e8b2ec7`. The bulk check of the numeric read's scorer remains: 862 texts of `97cd2d6f`, scores and probabilities within 1e-9. Its other parts are checked against recorded fixtures | 1,387 production lines, the `numeric-read/1`, `"learned"` slot and `bind_said_results` forms (DB-86, in part), one of PY-07's two routes | none expected | in review |
| K-13 | A metrics crate, its Python bindings and a script that watched run directories | `crates/qlm-metrics`, `qlm-python/src/metrics.rs`, `python/bin/qlm_watch.py` | Research fits that Python ran | none needed: a fit reports through `qlm fit`, and a file's hash is one line of Python's standard library | none | The full Rust and Python suites; 1,000 recorded predictions | One crate, 491 lines and their bindings | none expected | in review |
| K-14 | A second implementation of addressing over an array of words (DB-85), and the read path option that selected it | `qlm-block/src/model/routing.rs`, `qlm-block/src/read.rs`, a Python binding | The Token graph read was checked against it | none needed | none | 1,312 tests of `qlm-block`. The reference in `tests/common/array_reader.rs` now scores from the learned arrays itself, and seven faults planted in the engine's scoring, weighting and value sum each fail tests. That is test code added: the file is 223 lines, from 81 | The array path, its options and the binding | none: no production path ran it | in review |
| K-15 | A separate reading of options in each of four places, three of which ignored an option they did not know, and a test file for a format 1 model | `qlm-cli/src/{run,pull}.rs`, `qlm-cli/src/block`, `qlm-cli/tests/block_bc.rs` | Each command read its own | One declaration for each command (`qlm-cli/src/options.rs`) | none | Every such command refuses an unknown option through the built program | **Consolidated.** The test file could never run: this engine refuses that model | none expected | in review |
| K-16 | Python's `qlm.transitional`: a composition and slot tables put together by hand in Python, beside the ones a checkpoint describes | `qlm-python/src/slots.rs`, `compose.rs`, `python/qlm/transitional.py` | Early checkpoints were built from Python parts | A composition comes only from a checkpoint | none | The Python suite. The slot edits that one Python test made are tested in Rust (`tests/cases/slot_edit.rs`) | **Deleted** the constructors, the slot tables and the module. `Composition`, `ComposedSession` and `SpellVocab` are now named in `qlm.block`: relocated. The text layer's test, which CI left out and which had failed since 21 December, is repaired and runs there | none expected | in review |
| K-17 | An open vocabulary made in Python, its second implementation there, and Python tests that only a model this engine refuses could run | `qlm-python/src/{spell,text,sections}.rs`, `python/tests/{text_reference,test_text_layer,test_del4_base_edits,test_graph_view,test_position_evidence}.py`; `address::top_k_full_sort` | The Python text layer was the reference for the port to Rust. The tests ran against DEL4-base-1's descendants | An open vocabulary comes only from a checkpoint | [Two bindings untested](#python-tests-that-no-model-could-run) | The open text layer equals the research code on 105 texts and 450 id sequences recorded without the engine (`tests/open_text.rs`). The closed layer still compares with the Python reference | **Deleted** the `SpellVocab` class, `CheckpointSections.spell_vocab`, `TextLayer`'s two optional arguments, the Python open vocabulary and the boundary pattern that guarded it. **Relocated** the full sort, a test reference, into the tests, with its test, which left `tests/execution.rs` | none: no production path ran it | in review |
| K-18 | A second copy of the story beside its Token nodes: every word's count and last sentence, the order of first use, the open sentence and the token count, with the code that rebuilt it, compared it at each push in debug builds and after each replay (L04) | `qlm-block/src/story/{state.rs,session/index.rs}`, `ReplayDifference::Store`, Python `StorySession.{sentences,current,story_counts}`, `STORY_INDEX_STORES` | The story read of formats 1 and 2 used the counts. #432 deleted that read | none needed: the number of tokens comes from the token graph | none | Edited stories equal fresh ones at every later position (`tests/story_edits.rs`); refusals and limits (`tests/story_session.rs`) | **Deleted** the copy, its checks and their names | The rebuild at each push made debug runs quadratic in the story. Release builds lose two arrays as long as the vocabulary for each session | in review |
| K-20 | QLM's own model files: formats 1, 2 and 3, their writers, readers, manifest, array files, download command and the crate that held them; and a Python route that saved a model from arrays (PY-07) | `crates/qlm-format`, `qlm-block/src/sections`, `model/load.rs`, `qlm-python/src/sections.rs`, `qlm pull` | QLM needed files before Knotrail could store a graph | One revision of a Knotrail graph, through `Repository` ([persistence](persistence.md)) | none for replacement. U-3 (a commit is held whole while it is published), U-4 and U-5 are open upstream | 1,000 recorded answers exact from saved revisions; nine registered fits repeated exactly from saved parents; six capabilities that no fit makes, each saved, answered by a new process, edited and undone | the crate, F01, DB-86, DB-95, PY-07 | see the page: opening 5.4 to 6.4 s against 8.7, equal peak memory, 1.2 MB for one changed number against a whole copy | retired |
| K-21 | A learned linear map as a step of the cycle, with its own row and column limits, refusal and matrix product | `qlm-block/src/cycle/dense.rs`, `cycle/{types,contract_error,search}.rs`, `maths.rs` | Written so that the cycle could also run dense transforms. No model declared one | none needed: a distribution step is the cycle's one dense computation | none | The full tests of `qlm-block`. No answer used it | **Deleted** the transform, its limits and `Matrix::{from_rows,row_times}`. A cycle configuration no longer hashes the two limits, so its semantics are `qlm.cycle.config/2` and every configuration id changes, with the derivation id of a numeric read | none: no production path ran it | in review |
| K-22 | Two ways to run a step outside the bounded cycle (DB-3): `invoke_step`, with its own configuration, candidate record, required operand and writes to the goal, and `effects::apply` | `qlm-block/src/invoke/{step,enumerate}.rs`, `effects/mod.rs` | They came before the cycle. Python drove them until K-9, and after that only tests did | none needed: `cycle::InvokeTransform` and `cycle::EffectTransform` | none | The tests of addressing, binding, repetition, constants, refusal and eligibility now run the cycle's own transform (`tests/invoke.rs`). Two contracts ended with the entry: a step without writes, and an operand that every binding must use | **Deleted** both entries and two allowances of the structural register | none: no production path ran them | in review |
| K-23 | Each Token's position in its sentence, stored a second time as an exact attribute, and a counter in `Document` that supplied it | `block.position` in `qlm-block/src/token_graph/mod.rs`, `cycle/writes/entry.rs`, `compose/document.rs` | The block read positions from it before the sentence relation held the order | `Graph::sentence_order`, over Knotrail's `chain` | none | The same test now checks each Token's place in its sentence's order. No production code read the attribute | **Deleted** the attribute, its writer and the counter, with eight accessors of the token order and the match relation that only tests used | one exact attribute fewer for every token | in review |
| K-24 | The story's own copy of the model and policy that its session holds | `qlm-block/src/story/session.rs` | The story once built a new session for each sentence | none needed: `Session` is the one owner | none | The story, origin, sequence and composition tests | **Consolidated**: two fields and their clones deleted | none | in review |
| K-25 | A replay computed again every distribution that a caller had ever asked for, and dropped it (part of L13). Every Token edit, every failed request that had written, and every look at an earlier position paid for it | `qlm-block/src/compose/reconstruct/replay.rs`, `compose/session/reads.rs` | The replay ran the public read, so that it left the same rows and names on the graph | none: Knotrail offers no part of this. `compose/steps/ready.rs` holds the half of a read that writes, and a read and a replay both use it | L13 stays: the log is still run from the start. Knotrail's `compute` was measured and is no cheaper ([a word as a Knotrail session](#a-word-as-a-knotrail-session)) | An edited session equals a new one that was given the edited words, on every answer, refusal, row, graph and log of random histories (`tests/common/histories.rs`), for the exact memory, slots, spelling, numeric read and copy read, and for a clause read with each form of its occurrence read. **Declared changes:** an edit is no longer refused because a distribution that was once read is past its work limit in the edited text; that read is then refused by name and costs the session nothing. A copy read whose state row is a distribution is refused when it is made: no saved model, test or caller has one | **Consolidated** the writing half of a read into one function. Nothing is retired | Composed model, every position read, one Token edit: 0.10 s to 0.004 s at 60 tokens, 0.42 s to 0.02 s at 240, 1.8 s to 0.20 s at 960 (CPU time) | in review |
| K-26 | A remembered proof that a slot binding may be read was dropped by any attribute written on a node it covers, also by the mark that an edit leaves on the word it changed (L21, W17). The next read then paid for the whole check again, so an edited session could reach a work limit where a new one with the same words did not | `qlm-block/src/state/validation.rs`, `cycle/selection/eligibility/verified.rs` | Relations were watched by name, attributes were not | none ([the audit](#the-runtime-mechanisms-audited)) | L21 and W17 stay | After any attribute the engine writes, and one it does not know, is written on any node of four small graphs, a proof that still stands agrees with a check made afresh. The test does not consult the watched names: without `retired`, `relation`, `rejected` or `expired` among them it fails. Without `committed` it does not, because that name only makes a Result eligible. 56 random histories no longer differ in what they can afford; one did before | Nothing is retired: this is a repair | **Declared change:** a proof survives more writes, so a read that ran out of its allowance before can now succeed. No distribution changes | in review |
| K-27 | Nine public items that no production code called (part of DB-87) | `ComposedSession::supplied_set`, `copy_read::FITTED_BEFORE_RECORDED`, `CountedGate::{lam_ids,n_words}`, `Completeness::is_complete`, `threshold_route`, `records_from_chain`, `graph_edit::set_mention_value`, `quantity::graph::reject_result` | Left by callers that were deleted earlier | none needed | none | The tests of routes, gates, addressing and mention edits. The fitting rule of a route is now written out in its test and shares no code with the engine | **Deleted** | none: no production path ran them | in review |
| K-28 | The maps that carry node ids across a session's edits were copied at every edit, and a roll-back computed two key maps and dropped them (part of L11, L12) | `Epochs::advanced` in `qlm-block/src/compose/reconstruct/identity.rs`, `adopt` in `compose/session/log.rs` | The maps were built beside the old ones, and a roll-back used the edit's way in | none: `identity::Identities` follows a node through a renumbering in ascending order. A replay builds another graph, and QLM pairs the two by logical key | L11 and L12 stay ([the audit](#the-other-sixteen-audited)) | The tests of epochs, edits, roll-backs and random histories | **Deleted** the copy and the second pass. Nothing is retired | An edit no longer copies 16 bytes for each node of each earlier edit's graph. A roll-back no longer names every node of two graphs | in review |
| K-29 | The composition's JSON configuration: a second written form of what a saved model holds as typed fields | `ComposeConfig::{to_json,from_json}` in `qlm-block/src/compose/config.rs`, `NumericReadConfig::from_json` in `compose/numeric_config.rs` | Format 2 stored the configuration as JSON | none needed: `qlm-block/src/saved` holds the fields | `NumericReadConfig::to_json` stays: a numeric step's content id is taken over its text | The refusals of a bad configuration are now tested on `check`, and those of a bad saved field on the saved model. Tests build the configuration as values. Three tests of the JSON reader itself ended with it | **Deleted** 484 production lines, with two errors that only the reader made | none: no production path ran it | in review |
| K-30 | The corrections that kept the total of each word class (left by DB-83) | `qlm-block/src/correct.rs`, `Selection::within_classes`, `Order::Shift` | The story's own scorer used them, and it was deleted earlier | none needed | none | The tests of selection and of the numeric read | **Deleted** 161 production lines | none: no production path ran them | in review |
| K-31 | A list of top stages that could only hold one numeric read, and a second copy of it on the composition | `ComposeConfig::top`, `TopStageConfig`, `Composition::top` in `qlm-block/src/compose/{config,mod}.rs` | Room for other kinds of top stage, which were never written | none needed: `ComposeConfig::numeric` is an `Option` | none | The composition, numeric and saved-model tests | **Consolidated**: 30 production lines | none | in review |
| K-32 | The exporter that rebuilt a saved model's sections from a composition | `Composition::to_sections` in `qlm-block/src/compose/sections.rs`, `GraphCalls::check_vocabulary` | It wrote format 2 checkpoints | none needed: a model is saved from its sections | none | Tests that need the sections of a composition build them in a fixture of 125 lines (`tests/common/described.rs`), which is test code and not counted as deleted. Assertions that compared the exporter with itself ended with it | **Deleted** 195 production lines and one allowance of the structural register | none: no production path ran it | in review |
| K-33 | Four options of the bounded cycle's search that always agreed | `Cut`, `Dedup`, `OnStateRefusal` and the fields of `Search` in `qlm-block/src/cycle/search.rs` | Each option was declared by itself, and only two combinations existed | none needed: `Search` is `Proposal` or `Exhaustive` | none | The content ids of both searches are tested against the hash of the four codes that recorded evidence has | **Consolidated**: 64 production lines | none | in review |
| K-34 | The same step written out more than once: the three reads of a composition when it is built, and the limits and the call of a read inside a word | `qlm-block/src/compose/sections.rs`, `compose/session/reads.rs` | Each read was added beside the last | none needed | none | The composition, session, replay and history tests | **Consolidated** | none | in review |
| K-35 | A second form of a program: rules over labels, with their own executor and verifier, a text parser, and conversions both ways | `qlm-program/src/{rules,lower}.rs`, `ProgramGraph::to_rules`, `parse_instr`, `snapshot`; `rules` in the result of `qlm-synth` | Programs acquired in Python came as rule text | none needed: `exec::run` runs the graph | none | The two recorded suites run on `exec::run` from the unchanged fixtures: 2,360 problems, each outcome, step count and state between (691,781 states) as recorded | **Deleted** 651 production lines | none: no command ran a rule | in review |
| K-36 | A second, sparse way to store the embeddings | `Embeddings::Sparse` and its conversions in `qlm-block/src/embed.rs`, `Model::with_sparse_embeddings` | It was written for sparse codes. No fit, saved model or command makes one | none needed: `Embeddings` is a table of rows | none | The session, graph-read and saved-model tests. The test that both forms agree went with the second form | **Deleted** 67 production lines, with two unused items of `qlm-alu` and `qlm-program` | none expected | in review |
| K-37 | Effects: a third kind of step, which wrote an event's new versions of state, and their acquisition from examples | `qlm-block/src/effects/`, `cycle/effect.rs`; `qlm-program/src/effect*`; `qlm-synth/src/effect*`; `Effect`, `EffectRefusal` and `acquire_effect` in Python; the `effect` request of `qlm-synth` | A capability ported from an experiment on supplied events. No saved model used it | none: the owner retired the capability on 30 December ([effects.md](effects.md)) | none | The ids of invocations and dense steps are pinned from outside the engine and did not move. The search configuration has a new id (`qlm.cycle.config/3`), because its effect bounds are gone | **Deleted** about 2,420 production lines, net, without comments and tests, with `labelled`, the exact and unknown forms of a version, and twelve allowances of the structural register, which only effects used. The branch `archive/unreached-capabilities-2026-12-30` keeps the code | none: both callers of the cycle had set every effect bound to 0. The recorded read costs caught one hidden use: effects declared the names of a version chain in every session. The cycle now declares them itself | in review |
| K-38 | Public items that only tests called, and a second rule for a full slot (the rest of the entry points of DB-87) | `commit_binding`, `declare_relations`, `slots::read_support` and `ReadSupport`, `quantity::graph::{write_result,status_in}`, `Composition::with_form_limits`; `Retain::Hard` in `slots/versions` | Tests outside the crate built their graphs with them. `Retain::Hard` refused a full slot; only `commit_binding` asked for it, so production never did | none needed | none | Every test stays, inside the crate or on a helper of the tests, except two assertions that a full slot refuses, which described only the deleted rule. The tests now bind by the rule that production uses: the oldest version that nothing depends on is retired | **Deleted** `Retain::Hard`, `with_form_limits`, `status_in`. **Relocated** to the tests: the others. 169 production lines fewer, without comments and tests | none: no production path ran them | in review |

### Python tests that no model could run

These tests needed a format 2 model with slots or a numeric read, which this engine refuses, so each one skipped and
passed. K-17 deletes them. The engine's behaviour is tested in Rust where the table says so:

| Deleted | Covered | Tested now in `crates/qlm-block/tests` |
|---|---|---|
| `test_del4_base_edits.py`, part 1 | A slot edited between two reads; a write of the same value changes nothing | `cases/slot_edit.rs` |
| the same, part 2 | An edit of a mention that an open read holds is refused, changes nothing, and is accepted later | `cases/graph_edit.rs`, `cases/numeric_offer.rs` |
| the same, row evidence | Each candidate's scorer terms add up to its score | `cases/row_evidence.rs`, `quantity_scorer.rs` |
| `test_graph_view.py`, part 2 | A mention's value edited, restored and pointed elsewhere | `cases/graph_edit.rs`, `cases/numeric_identity.rs` |
| `test_graph_view.py`, part 5 | A Token edit equals a session that began with the edited text | `cases/token_edit.rs`; part 4 does the same from Python on the fitted model |
| `test_position_evidence.py`, spelling | Inside a spelled word no lower read is reported | `compose_atomic.rs` (new), `compose_numeric.rs` |
| `test_position_evidence.py`, numeric | The report of an open numeric read, which commits nothing | `cases/row_evidence.rs` (extended) |
| `test_position_evidence.py`, slots | The substage that a slot step reports | nothing |

Three Python conversions have no test: an accepted slot edit, the fields of `HeldByOpenRead`, and
`invoke_rows(evidence=...)`. This is DB-100.
**Owner:** Engine. **Exit test:** a saved model that has slots and a numeric read runs one accepted edit of each kind, one held edit and one row evidence request from Python, and reads a slot step's
evidence.

### Structural allowances

The structural register lists every direct graph write, private softmax and execution entry that the
[ratchet](guardian.md#structural-ratchet) finds, and a change may only remove lines. K-6 and K-7 first added 15,
14 of them because `qlm-wgraph`, which the scan did not cover, became part of `qlm-block`. That was wrong: approval cannot clear
an added line, and the rule forbids regenerating the register. The code changed instead, and no line is added now:

- A dense step writes its Result as one list through the common write executor. It therefore also pins the identity
  revision of an operand that has one, as every other derived Result does.
- A new sentence and its place in the order go through the same executor. The state module no longer writes language
  structure.
- `maths::softmax` is gone. The shared reduction holds the one pairwise softmax.
- Each store write has one primitive, which returns what undoes it. The direct and the reversible writer share it,
  where each had its own copy of every operation.
- `Matrix::apply` is now `row_times`, and the walk's `select` is `followed`. Neither applies a program nor selects by
  score, and the constitution gives one name one meaning. These two lines went by renaming.

## Clean break

The owner ruled on 29 December 2026 that backwards compatibility is not a requirement. Interfaces, formats and loaders
may change or go, without shims, adapters or migration tools. Correctness still has to be shown.

**Recoverable baseline:** `main` at `4e8b2ec7`. It builds, loads every format 3 checkpoint and holds everything this
programme deletes. Check it out to reproduce an earlier result. Models, datasets and research records are not touched.

## Waves

| Wave | Objective | State |
|---|---|---|
| 0 | Baseline, audit and measurements | baseline recorded; audit in progress |
| 1 | Knotrail 0.10.1 | K-1 |
| 2 | Delete legacy interfaces, formats and execution paths | #432, K-3 |
| 3 | Dissolve `qlm-wgraph` | done: K-2 to K-7. [What remains](#what-remains-of-the-graph-state) |
| 4 | Identity, mutation, history and persistence | persistence under investigation |
| 5 | Computational execution and dependencies | not started |
| 6 | Examine every remaining crate again | first answers below |
| 7 | Scientific qualification and review | not started |

Discoveries from Zero and ORGANISE come after wave 7 and are not part of this programme.

## Crates

The question for each: with Knotrail 0.10.1 available, would we create this crate today? Lines are production Rust at
`4e8b2ec7`, without comments, blank lines or tests. These are first answers from reading, to be confirmed in wave 6.

| Crate | Lines | Depends on | Answer | Why, and where the rest goes |
|---|---:|---|---|---|
| `qlm-alu` | 673 | none | RETAIN | Exact values and operations |
| `qlm-store` | 330 | alu | CONSOLIDATED (K-10) | Registers and memory that only program execution uses: now `qlm-program`'s `store` |
| `qlm-step` | 466 | alu, store | CONSOLIDATED (K-10) | The instruction loop of the same executor: now `qlm-program`'s `step` |
| `qlm-program` | 4,494 | alu, store, step | RETAIN | What an acquired program is |
| `qlm-synth` | 4,854 | program and below | RETAIN | How a program is acquired. `rows.rs` and `subgoal.rs` had no production caller and are deleted (K-8) |
| `qlm-wgraph` | 6,096 | knotrail, alu | DISSOLVED (K-7) | [Where it went](#dissolving-qlm-wgraph) |
| `qlm-block` | 58,155 | all but synth | RETAIN, split later | The language model. Two thirds of the engine, so waves 4 and 5 decide its shape |
| `qlm-format` | 1,431 | none | DELETED (K-20) | A model is saved as a Knotrail graph |
| `qlm-metrics` | 491 | none | DELETED (K-13) | Metrics, role statistics and run directories had no caller |
| `qlm-api` | 606 | block, wgraph, format | RETAIN | The model-facing interface |
| `qlm-server` | 380 | api | RETAIN | Transports |
| `qlm-cli` | 1,389 | block, wgraph, format, api, server | RETAIN | It should reach the model through `qlm-api` only |
| `qlm-python` | 10,584 | nearly all | to examine | Binds internals crate by crate. A binding of the public interface would be far smaller |

## Dissolving `qlm-wgraph`

The crate is gone (K-7), and no other graph crate, adapter or facade took its place.

| Modules | Lines | Destination |
|---|---:|---|
| `lift`, `ops`, `typed_features`, `bench_data`, the passes in `graph`, features in `node` | 995 | Deleted (K-3) |
| `decoder`, and Newton in `descent` | 337 and about 200 | Deleted (K-4) |
| `dense_address`, the unused policies and paths | about 420 | Deleted (K-6) |
| `factorise`, the rest of `descent` | about 570 | Moved to `qlm-block`'s `fit`, their only production user (K-4) |
| `linalg`, `decay`, `admission` | 259 | `qlm-block`: `maths`, `select/decay`, `story/rules` |
| `occurrence`, `sequence` | 554 | `qlm-block`: `spell/remembered`, `exact/preceding`, `state/sequence` and `state/runs` |
| `policies`, `path`, `address` | 1,359 | `qlm-block`: `reads` (870 lines), scoring and eligibility over typed relations |
| `state`, `journal`, `validation`, `region`, `dense`, `compare`, `graph`, `node` | about 1,650 | `qlm-block`: `state`. Its internals are private to that module |

Moving a module is dissolution and is not counted as a retired mechanism.

### What remains of the graph state

`qlm-block/src/state` holds 2,210 production lines. Storage, order, indexes, renumbering and undo inside it are
Knotrail's. Each part below says why QLM still has code there, and what would remove it.

| Part | Lines | Responsibility | Knotrail underneath | Why it is still here | Destination |
|---|---:|---|---|---|---|
| `mod`, `graph`, `node` | 355 | One session's Tokens, typed nodes, provenance, model references and budgets | `linked`, `attributes`, `postings` | Node kinds, provenance and Tokens are the model's. Holding the stores together is not | Kinds and provenance stay. The holding goes with U-2 |
| `edges` | 177 | Typed writes of relations | `linked` | Each write is charged, checked and recorded for undo across several stores | U-2 |
| `journal` | 202 | One undo across every store | `undo` | `undo` reverses one owner's edits. Five stores must reverse together | U-2 |
| `validation` | 186 | A cache of nodes that a reader has already proved eligible, dropped when one of their inputs changes | none | Measured on 29 December by never filling it, on slot documents. Every answer and version is the same: with ten times the read allowance, the 64 tests that read slots all pass, frozen digests included. The charged reads are not: 28 against 57 for one sentence, 152 against 475 for two, 583 against 2,237 for four. At the standard allowance 7 of those tests are refused | **Owner:** Engine, wave 5. **Exit test:** settlement hands its proof to the reader, this file is deleted, and the 64 tests pass at the standard allowance |
| `region` | 193 | A scratch region, closed by keeping what the chosen results need | `rows`, `linked` | Keeping and renumbering must agree across every store | U-2 |
| `dense` | 184 | Numeric vectors on nodes | `rows` | Numeric working memory, not graph structure | Stays |
| `difference` | 148 | Two graphs compared by meaning, for replay checks | none | It names the model's kinds and provenance in its answer | Examine in wave 4 |
| `sequence` | 247 | The order of Tokens and whether it is proven | `chain` | U-1 | U-1 |
| `runs` | 418 | Which occurrences of a form are eligible, kept as spans | `linked` | W11 and W12. The Knotrail trial of W12 used 1.5 to 3.1 times the memory | Examine again in wave 5 |
| `vocabulary` | 100 | Names of relations and attributes, and the two id types | `names` | Reserved names are the model's | Stays, smaller |

What is left of the old crate is live code in three parts. Nothing in it lacks a production caller.

- **QLM's own types** (`vocabulary`, `node`, `mod`, `graph`, `dense`, `difference`: 798 lines). What a node is, who
  wrote it and what a session may hold.
- **Keeping Knotrail's stores in step** (`edges`, `journal`, `region`, `validation`, `sequence`: 998 lines). One undo and
  one region close over five stores, and the proof of Token order. U-1 and U-2 would remove most of it.
- **Occurrence runs** (`runs`: 401 lines). Language, not graph structure. It belongs with `occurrence`. Moving it retires
  nothing, so it waits for the review of the reads that use it.

## The runtime mechanisms, audited

Read from the code on 30 December 2026, on Knotrail 0.10.2. The question for each was whether it can be deleted, joined to
another, or handed to Knotrail. K-21 to K-24 are what could go. The rest stays, for the reason and on the evidence given.

| Id | What it decides | Outcome | Why, and on what evidence |
|---|---|---|---|
| L13 | A failed request, or an edit, rebuilds the session from its committed transitions | Retain | Every later position depends on the carried state, so a correction reruns them all. [Measured](#a-word-as-a-knotrail-session): Knotrail's correction is no cheaper than running every word again |
| L14 | A declared order of steps reads only what an earlier step made | Retain | It checks a list once, when the model opens. There is no scheduler to replace |
| L18 | Whether a node may still be used, through all that it depends on | Retain | Three rules (any, every, this revision) and a charge for each visit are the model's |
| L21 | Whether a held Result answers the same call again | Retain | It compares operands and their revisions, and refuses two answers |
| L23 | Which deferred bindings wake when a mention changes | Retain, blocked in Knotrail | The wake runs in the transaction that changed the mention. A Knotrail wait wakes at a later tick |
| L25 | The wiring of a declared graph of two to six calls | Retain | Lowering of model data. It runs nothing |
| L26 | What a call still waits for, and whether it may try again | Retain | The wait is an Event on the working graph, sealed to its producer, with its own allowance |
| L30 | A new use is proved from the receipt of its own write | Retain | Without it, 7 of the 1,359 `qlm-block` tests fail: five that admit slot documents and edits, which exceed the standard allowance, one that counts admitted layouts (166 against 296), and one that checks what the proof covers |
| L31 | The current versions found by one read are used through that read | Retain | It lives for one call. It is scratch, not state |
| L32 | Which old version a full slot may drop | Retain | A retention rule of the model |
| S01 | Which programs are still possible after each example | Retain | Exact search over program parts, not graph structure |
| S04 | The same pure call is made once in a search | Retain | A call takes less time than Knotrail's session needs to examine an operation. The full logical work is still charged |
| S05 | The order of the steps in an acquired program | Retain | It fixes the program's identity |
| W11 | Which earlier words match, kept on the graph with their sources | Retain | A stale match is refused by name and prepared again. Accessors that only tests used are deleted |
| W17 | A node already proved eligible stays so until an input changes | Retain for now | Measured in [What remains](#what-remains-of-the-graph-state). Its exit test stands |
| Session caches | The distribution of the current position, before and inside a spelled word | Retain | One position only, dropped by the next word or any edit. The two have different lives |
| `sequence` | The proven order of Tokens | Blocked on U-1 | Already on `chain` |
| `journal`, `region` | One undo and one region over five stores | Blocked on U-2 | Already on `undo` and `rows` |
| `difference` | The first difference between two graphs | Retain | The replay check and the document source use it in production |

### The other sixteen, audited

Read from the code on 30 December 2026, on Knotrail 0.10.2, with the same question. K-28 is what could go. No mechanism is
retired.

| Id | What it decides | Outcome | Why, and on what evidence |
|---|---|---|---|
| L11 | Which node an id from before an edit names now | Retain, repaired by K-28 | An edit builds a second graph, and its nodes are paired by meaning (a Token's place, a word's rank among namesakes), in any order. `identity::Identities` needs one graph and ascending ids |
| L17 | Which revision of a mention's identity a use is pinned to | Consolidated already | It has no walker of its own: `revisions.rs` and `effects/state.rs` call the one in `slots/versions.rs`. What is left is the rule for pins, pending uses and refusals |
| L22 | The current version of a slot, and the version as of a place | Retain | The one chain walker, for slots, entity state and mention identity. Each visit is charged. The queries as of a place have only test callers, and are the owner's decision (DB-87) |
| L12 | A request is atomic | Retain | It holds counts and no earlier images. The restoring is L13's replay |
| L15 | Whether a list of writes may be made, before any is made | Retain | The rules, their order and the charge for each read are the model's. The cycle check is `knotrail::acyclic`, and the undo is `knotrail::undo`. Applying first and undoing on refusal would change which refusal is given, and charge for a journal that ordinary writes do not keep |
| W01 | What one session may hold, and what a region may write | Retain, blocked on U-2 | Budgets and kinds are the model's. The calls that keep five stores in step wait for U-2 |
| W03 | Which node is the n-th Token | Retain | One list of ids. The links between the Tokens are on `chain` (U-1) |
| W13 | The numbered edges and clocks that one request has read | Retain | Scratch for one request on one unchanged graph, read from `linked`. Its sizes are charged |
| W14 | The weights and traces of a declared path | Retain | Repeated steps are visited by `knotrail::walk`, and two-hop reads by `knotrail::visit`. How paths join, and which weight stands, is the model's |
| L37 | The learned counts of the exact memory | Retain | Measured on a million rows and a million reads: sorted columns take 16 bytes a row and 0.22 s, `postings` takes 34 for its index, and 8 more for the word and count, and 0.19 s |
| L39 | Which row of the model a word's name is | Retain | One map from a name to one row. Two rows with one name are refused, where `postings` would hold both |
| L03 | The prediction of the pending position | Retain | One position, tied to one revision of the graph |
| L10 | The distributions that later steps of the same position read | Retain | One position, dropped by the next word or an edit |
| P01 | What a program is | Retain | A value with a fixed identity, not a store: no reverse index and no edges to maintain. Its depth is bounded |
| P06 | Which capabilities a capability is built from | Retain | An id is a hash over the parts, so a cycle cannot be written, and every entry is hashed again when it is checked. There is nothing for `acyclic` to refuse |
| S02 | The terms of a search, and the program that one of them is | Retain | A term refers only to earlier terms. Finding the reachable ones is a loop of eight lines, and `qlm-synth` does not depend on Knotrail |

### A word as a Knotrail session

A trial outside this repository ran one position's chain, eleven operations over a row of numbers, for 200 words: as a loop,
and as a `compute` session with one tick for each word. The last row is the same bit for bit. Microseconds a word, Apple
silicon, on a busy machine:

| Row width | Loop | Session | Session, identity from one number |
|---:|---:|---:|---:|
| 4,000 | 27 to 30 | 285 to 291 | 76 |
| 12,000 | 90 to 95 | 758 to 767 | 136 to 138 |

Most of the cost is the identity of each value: Knotrail asks for it 13 to 16 times a word, and an honest one hashes
the whole row. The last column breaks Knotrail's contract, and shows only where the time goes. Correcting the first word took
24 ms at width 12,000, against 18 to 19 ms for the loop to run all 200 words again.

There is a second difference. A push lets each step read what earlier steps wrote in the same push. An edit that a
Knotrail operation makes is seen from the next tick. So QLM keeps its chain, and does not run a second one beside it.

## Totals

Production Rust lines are counted as above. The last column is the branch that deletes `qlm-format`, with K-21
to K-24 on top, which took 491 production lines (75,121 before them).

| Measure | Baseline `4e8b2ec7` | Now |
|---|---:|---:|
| Production Rust lines | 89,949 | 74,630 |
| of these in `qlm-wgraph` | 6,096 | 0 (2,197 remain as `qlm-block/src/state`) |
| Crates | 13 | 8 |
| Rust files over 800 lines, tests included | 23 | 12, all of them tests (DB-98) |
| Mechanisms retired | 0 | 6 (K-3, K-4, K-6, in K-8 two searches, and K-9) |
| Behavioural obligations retired | 6 of 43 | 11 of 43 (B4.5 here; B2.4, B3.2, B4.4 and B5.5 were deleted on 26 and 27 December and not counted) |
| Lines in the structural register | 115 | 91 |
| Private value indexes in the graph | 2 | 0 |
| Knotrail capabilities newly adopted | 0 | 1 (`postings` for node kinds and model objects) |
| Packages in the lock file | 126 | 151: five of QLM's crates went, and saving in Knotrail brings SQLite and what builds it |

### Deleted, moved and merged

A line that moved is still a line of this engine. These figures separate the two for the largest steps.

| Outcome | What |
|---|---|
| Deleted | Formats 1 and 2 with their mechanisms (#432), K-3, K-4 but for the factorisation, K-6 but for 80 lines, K-8, K-9, K-11 to K-14, K-21 to K-23 |
| Relocated | 2,197 lines of graph state and 870 of typed reads from `qlm-wgraph`; its factorisation, decay and linear algebra; `qlm-store` and `qlm-step`; `transitional.rs`, now test support in `quantity/of_tokens.rs` |
| Consolidated | K-5: three ways to know the Token order into one mark. K-24: two holders of the story's model into one |
| Remaining | [The graph state](#what-remains-of-the-graph-state), and waves 4 to 6 |

## Measurements

K-2 to K-5 together, `9ee01526` against K-1, 29 December 2026, Apple silicon. Each run is one process that opens the
checkpoint, reads a document and predicts one word. The figures are instructions retired beyond a one-word document, in
millions. They repeat closely, where the processor time of the same runs varied by up to two seconds.

| Words | Native, before | Native, after | Composed, before | Composed, after |
|---:|---:|---:|---:|---:|
| 500 | 499 | 44 | 1,143 | 534 |
| 1,000 | 1,841 | 109 | 4,498 | 1,948 |
| 2,000 | 7,073 | 295 | 18,014 | 7,436 |

Every prediction is the same. Opening costs about 68,400 million before and after. Peak memory is 1,606 to 1,638 MB
before and 1,606 to 1,634 MB after. The composed model still grows faster than the document: that remains open.
Checkpoints are unchanged, so storage is too.

## Conditions on a trial of `compute::Evolution`

QLM uses no evolution today. Knotrail reported a fault in 0.10.0 and 0.10.1 on 29 December 2026: after a refutation in a
repository, the first save of another evolution can share the results of a wrong operation with healthy evolutions.
`begin_evolution` does not protect fully there, because a refutation can be saved between it and the first save.

0.10.2, which QLM now depends on, repairs it. The evidence is Knotrail's own: its 20 tests of the fault pass in the
unmodified published crate (`doubt_shares_nothing`, `suspect_results`, `untrusted_results`; run on 30 December 2026). QLM ran
no evolution of its own. So the first trial of one starts with a test of this fault on QLM's operations, and starts
with `begin_evolution`.

## Conditions on sharing results between contexts

The Knotrail session reported these on 29 December 2026, from its own recovery work. They bind wave 5, not this change.

- A shared result has to say where it came from, when it was qualified and what depends on it. In Knotrail's case, a
  session that was recovered incompletely gave wrong values to healthy learners, and nothing refused them.
- Correcting one context can leave another wrong. A correction has to reach every consumer of a shared result.
- Recovery can be interrupted and started again. Trust returns only by an explicit act, when all of it is through.
- Knotrail cannot list the sessions in a repository, so QLM keeps the list from the first session.

## Upstream gaps

An entry names the capability, QLM's use, the workaround, a proposed public API, the debt that it would retire, and the
expected cost in time and memory.

### U-1: extend a line that is already proven

- **Capability.** `knotrail::chain::follow` proves a line from nothing, at a cost that grows with its length. There is no
  public way to say that a line was proven, to add one node to it, or to learn that a link took the proof back.
- **QLM's use.** Every word of a document is read against the order of all the words before it.
- **Workaround.** `qlm-block/src/state/sequence/line.rs`: two counts, moved by QLM's own edge writes.
- **Proposed API.** A line kept beside `linked::Linked`: told of each `Change`, it extends by a node in constant time,
  shortens when a link inside it changes, restores with an undo, and lends the ordered nodes while the proof holds.
- **It would retire** `line.rs` and the calls that keep it current.
- **Cost.** Constant time for each write to the watched relation, one word of memory for each line, no walk for a read.

### U-2: one undo and one region over several structures

- **Capability.** `linked`, `attributes`, `postings` and `rows` each keep one kind of fact about the same dense ids.
  `undo::Edits` reverses the edits of one owner, and each structure renumbers itself. No public type applies one
  transaction, or closes one region, across several of them.
- **QLM's use.** One typed write adds a node, its attributes and its relations. A refusal has to leave all of them as
  they were. A scratch region has to keep the same nodes, under the same new ids, in every structure.
- **Workaround.** `qlm-block/src/state`: `edges`, `journal` and `region`.
- **Proposed API.** A set of structures over one id space that the caller composes. It adds and removes a node in all of
  them, records one reversal, and closes a region from the kept roots with one renumbering that it returns. Costs are
  charged through the caller's budget. Node kinds and value types stay the caller's.
- **It would retire** the workaround above and the invariants between the stores that QLM now maintains.
- **Cost.** No more than today: one reversal for each edit, and a region close in proportion to the region.

### U-7: an identity for a large value without hashing it

Reported as [knotrail#164](https://github.com/chrishayuk/knotrail/issues/164), with a complete benchmark. Measured on 30 December
2026 with 0.10.2 on an Apple M3 Max, in microseconds an input (median of 5, one worker, load average about 6). The chain has 12
operations, 11 of which make a row:

| Row width | Loop | Session, SHA-256 | Session, BLAKE3 | Session, identity from one number |
|---:|---:|---:|---:|---:|
| 1,000 | 4.4 | 82.7 | 109.0 | 40.2 |
| 4,000 | 17.0 | 225.4 | 267.6 | 54.8 |
| 12,000 | 61.8 | 616.1 | 704.9 | 94.4 |

`Dependence::History` costs the same as `Dependence::Value`: the session asks for 13 identities an input with both. The last column
breaks Knotrail's contract and shows only where the time goes. QLM has no `compute` session in use, so nothing here measures one on a
real document. A session that computed an identity only when something asks for it might meet the need without a declaration.

- **Capability.** `compute::Operations::identity` must name a value by its content, and a session asks for it many times.
  For a row of 12,000 numbers the hash costs more than the operation that made the row.
- **QLM's use.** Every distribution step makes a new row of that size at each word.
- **Workaround.** None. QLM runs its own chain.
- **Proposed API.** Let an operation declare that it is a pure function of its inputs. The session then names the value by
  the operation's version and the names of its inputs, and asks once.
- **It would retire** nothing alone. With edits that later operations of the same tick can see, a trial of the
  distribution chain (L14) and of replay (L13) could be repeated.
- **Cost.** One hash of a few names for each operation, whatever the size of the value.
