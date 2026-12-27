# Status: implemented, transitional, target

## Published baseline · 20 December 2026

[Main 57839f59](https://github.com/chrishayuk/qlm/commit/57839f59d9045104b27add8ddcaf1708e6cb7a39)
includes typed alphabet refusals, the standalone [UTF-8 probe](source-occurrences.md)
and [bounded relational acquisition](occurrence-acquisition.md). The latter is
approved under a temporary rule 9 exception. It does not qualify native-0b.
The [roadmap](../../ROADMAP.md) lists the next acceptance tests.

The [earlier integrated review](integration-b18bc928.md) rated four conditions
partial and two unmet at b18bc928. That score belongs to its reviewed tree.
The [full source review](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7892466272)
identified additional correctness and Workbench issues. See the
[stabilisation gates](../../ROADMAP.md#stabilisation-first). The review did
not execute the failure cases. A new integrated verdict remains outstanding.

The [guardian assessment of e324a565](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7916378819) found no regression from #268 to #281
and withheld independent acceptance. A superseded mention remains a whole-graph operand (G-1).
Intervention retirement ignores pins (G-2). The A1 exit test is unmet and main is unprotected.
Delivery assigned G-1 and G-2 to a separate change (rows A3 and A11a) and G-3 to lexical identity (F1/N-D).

**18 December 2026.** The original recount is pinned below. The updates through #212
reflect main at `9215e5c9`. See the [guardian review](guardian.md) for acceptance criteria.

- **F**: implemented, fundamental.
- **O**: an efficient implementation of a fundamental operation, kept.
- **T**: transitional, kept until migration. Equivalent changes require parity. Semantic replacements use the [B2Y comparison rules](guardian.md#b2y-and-del4).
- **Target**: not yet built.

The full inventory is [`../stocktake/`](../stocktake/README.md). The gap register for identity and reductions is
[graph-native-audit.md](graph-native-audit.md). Dated inventories describe their pinned trees. Use the published baseline above for later changes.

See the [19 December source assessment](native-acquisition.md) and
[Python dependency register](python-debt.md). Component tests cannot close a production
identity, history or acquisition gap.

## DEL4 Stable audit register

[Full review at 57839f59](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7892466272). Numbers follow the review. These are open until independently verified on main. A reported failure mode is a regression target. Reproduce it before claiming a fix. The only two narrow fixes verified at 93a69520 are refusal of generic pending-role removal and direct non-finite Token writes (#268). E3 and E4 cover the remaining paths.

| ID | Owner | Risk and required exit test |
|---|---|---|
| A1 | Session | Replay shifts log entries. Vary WordStart count and kind during TokenSet. Refuse before adoption, preserve all keys and verify subsequent undo and replay. At e324a565 both regressions inject the fault. No test applies a TokenSet that changes the WordStart count. |
| A2 | Graph writes | Pending role deletion fixed by #268. Keep mixed-list and legal binding controls. E3 must cover version and dependency clears separately. |
| A3 | Computation | Whole-graph invocation and scoring now enumerate eligible Results together. A fixed derivation refuses stale Results before scoring and application. Verify the [repointing control](../../crates/qlm-block/tests/capability_address.rs) and [saved proposals](../../crates/qlm-block/tests/cycle_result_eligibility.rs) on main. The fallible `Address` adapter propagates dependency cycles as `ScorerError::Eligibility`. An expired extension leaves sibling derivations available. At e324a565 a mention superseded by a value edit stayed an operand (guardian finding G-1, reproduced). Operands, ranks, state features and capability scores now read current quantities only. A [saved proposal](../../crates/qlm-block/tests/cycle_result_eligibility.rs) naming a superseded one is refused as `NotCurrent`. The frame read refuses a Token whose `mentions` edge names a mention that is not current (`FrameRefusal::NotCurrent`). Verify the [mention edit](../../crates/qlm-block/tests/cases/graph_edit.rs) on main. An identified mention still offers its observed value here (LI-9 unresolved uses). |
| A4 | Session | Earlier Results depend on allocation. Edit a value, renumber nodes and refuse a later Result while preserving the earlier one. Check open-sentence membership by relation. |
| A5 | Session | Failed reads leave rows or types. Force refusal after preparation without node growth, then compare full graph, log, histories and next prediction to a fresh prefix. |
| A6 | Graph writes | Dense, distribution and effect writes bypass pins. Use shared write planning. Repoint an input, check dependent eligibility, cycle rejection and exact rollback on budget failure. |
| A7 | Working graph | Direct Token write panic fixed by #268. Keep mixed finite and non-finite update tests. E4 must cover lift scores independently. |
| A8 | Addressing | The shared `Address` contract now returns a typed result. [Capability queries](../../crates/qlm-block/tests/capability_address.rs) preserve eligibility failures and [dense queries](../../crates/qlm-wgraph/tests/refusals.rs) refuse overflow. Engine convergence tracks two remaining cases under A13. Replace the text in `ScorerError::Candidates` with typed lookup errors and require a missing query node in `Graph::address_from` to return an error while a valid query without matches still succeeds with an empty list. |
| A9 | Working graph | End and class features use dummy state. Compare document sentence and class rows with model-supplied END and classes including ordinary word zero. |
| A10 | Tokenisation | Reject duplicate vocabulary strings on load, write and direct encoder construction. Preserve round trips for every distinct admitted ID. |
| A11a | Slots | Dead consumers can exhaust retention. Exit test: only a live, eligible consumer pins. Expired and ineligible support can retire within the span limit while live dependencies stay pinned and history readable. Set, clear and move share one lifecycle: the edit succeeds, the version it ends is superseded and keeps its value, and each reader is ineligible for a named cause (guardian finding G-2, reproduced at e324a565). Verify the [lifecycle and its unread control](../../crates/qlm-block/tests/cases/slot_edit.rs) on main. `SlotView::pinned` still counts every incoming `derived_from`. Open decision: a reader is eligible only while its version is current, so counting eligible readers alone would unpin every superseded version and let the span limit erase values that past reads name. Decide first which history the limit must keep. Until then a slot whose every live version was read refuses its next write with `AllVersionsRequired`. Test one dead and one live reader at `max_versions` 1 and 2. |
| A11b | Slots | Pins use word equality. Bind equally named entities independently and pin only the version witnessed by the chosen occurrence. |
| A12 | Computation | Supplied operations mislabelled acquired. Match provenance and ordered bindings across both invocation routes and reuse exactly one eligible equivalent. |
| A13a | Sampling | Refuse empty distributions and invalid draws without indexing, panicking or inventing ID zero. |
| A13b | Addressing | Missing attribute bias silently contributes zero. Refuse missing input distinctly from a present zero. |
| A13c | Working graph | Require canonical numbered edges. Reject +1 and 01 while accepting 1. |
| A13d | Replay | Change only an open region, empty dense declaration, token revision or program table. Compare each or explicitly prove and document its derivability. |
| A13e | Step execution | Bound trace storage for untraced calls. Check equivalent results with tracing off under a long step limit. |
| A13f | Programs | Replace hidden construction budgets with caller limits. Test exact exhaustion and cancellation. |
| A13g | Tokenisation | Test spelling mass through the last representable byte length. Require identical fit and inference behaviour at the cutoff. |
| A13h | Acquisition | Replace matching the text of a walk-budget error. Verify typed path exhaustion in both fitting and execution. |
| A13i | Tokenisation | Reject invalid open-vocabulary IDs at decode, preserving valid spellings and END. |
| A13j | Optimisation | Reject zero L-BFGS memory consistently across fit entry points without beginning an iteration. |
| A13k | Exact memory | Require positive floor for unseen outcomes and test normalization at load and construction. |
| A13l | Graph writes | Reject generic changes to block.position and other sequence-owned attributes while the token writer still works. |
| A13m | Session | Clear step faults per request. A second refusal must report its own cause and a subsequent success no stale fault. |
| A14 | Bindings | Guard standalone Python add_edge, set_edge, remove_edges, set_attr and set_dense. Attempt reserved rewrites before cycle, invoke and effects. Verify unchanged state and ordinary writes. |
| A15 | Session and API | [Guardian G-4 at e324a565](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7916378819). Cache rebuild checks run only in debug builds: `check_indexes` in `story/session.rs` and the numeric word index in `compose/numeric_step.rs` sit under `debug_assert`. The shared API runs `replay_difference` only when an occurrence section is present. Engine convergence owns this. Inject a stale story store and a stale word index in a release build. Require a typed refusal or a detected replay difference for every composition, and bit-identical output without the fault. |
| A16 | Computation | [Guardian G-6 at e324a565](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7916378819). `cycle/selection.rs` reported one boolean for five causes of ineligibility: expired, rejected, superseded source, retired source and no eligible identity candidate. `ineligibility` now returns the cause and its node, and `NotCurrent` says whether the quantity was superseded, rejected or retired. `run_cycle` refuses a problem quantity that is not current once, at its start (`ConfigError::NotCurrent`), in place of one undecided cut per extension. Verify the [entry refusal](../../crates/qlm-block/tests/cycle_result_eligibility.rs) on main. Still open: `IneligibleResult` carries no cause and the driver files it under `cut.undecided`. Engine convergence owns this. Expire one operand and supersede the source of another. `Completeness` must name each node with its own cause, and a fully evaluated rejection must add no cut. |
| A17 | Graph dependence | [Guardian G-7 at e324a565](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7916378819). `graph-dependence-001` covers the slot and numeric reads on supplied fixtures only. Copy, story, exact memory and Boolean have no relationship intervention and no unmeasured record. The early `ownership/remove-identity` control cost zero bits. On the corrected branch removal must lower the target. LI-1a has a separate damaged-head test. `tests/dependence/score.rs` writes constant policy, refusal and pairing fields. Engine convergence owns the harness and Delivery freezes the population. Add one redirect, matched same-relation sham, undo and sequence-only control per active read, or an explicit unmeasured record. Predeclare the identity-removal outcome on a namesake fixture where label and identity disagree. Report measured eligible, refused and paired counts. |
| P1 | Repository owner | Protect main. Demonstrate that a missing required check prevents merge and verify the effective rules with a read-back. |
| P2 | Architecture CI | Allow documented historical deletion evidence for PY-01 through PY-06. Test missing proof and reintroduced code. Retire rows separately after the base checker changes. |
| P3 | Architecture CI | Require non-empty Rust-only test runs. A renamed or ignored test must fail the check. |
| P4 | Architecture CI | Reject empty or placeholder production answers while allowing the documented docs and tests exception. |
| P5 | Architecture CI | Guard CI workflows, Makefile, CLI tests and invariant helpers. Change a helper assertion and require review. |
| P6 | Checkpoint loader | Remove or isolate the Python section writer and nr7 route. Produce a current checkpoint without Python and keep frozen artifacts reproducible. |
| U1 | Numerics | Consolidate softmax and log reductions. Verify bit parity on finite controls and typed empty, impossible and non-finite cases. |
| U2 | Computation | Share operand enumeration and ranking. The whole-graph route and a kept derivation both test currency with `slots::is_current`. Both routes now use `feature_operands` for ranking (#327). Compare ordered references, features and eligibility, including repeated inputs. |
| U3 | Format | Consolidate digest framing and hex encoding without changing any known identifier. Compare golden bytes and checkpoint IDs. |
| U4 | Engine and bindings | Retire overdue E2 text errors across operators, fitting, execution and FFI. Preserve refusal variants and Python interruptions end to end. `ComposedSession::write_token` (`compose/session/token.rs`) is one of these places: a push returns text, so the typed `Unresolved`, `FormRefusal` and `WriteRefusal` of the lexical writer end there. |
| U5 | Engine | Resolve R4 by routing prepare and read writes through the transaction. Fail midway and verify byte-identical prior state. |
| U6 | Engine | Remove unreachable key and section replacement paths or cover them with reachable refusal tests. |
| U7 | Engine | Replace magic stage names, type strings, fixed capacities, sentinels and manual link enumeration with shared definitions. Add an address and verify replay still covers it. |
| U8 | Crate owners | Split oversized modules and long write, cycle and admission functions by responsibility. Compare behaviour, inventory and file sizes after each change. |
| W1 | Workbench | Keep one tracked app. Build from clean sources, obtain owner confirmation before retiring private copies and remove patch-script dependencies. |
| W2 | Workbench | Route Chat's views by the capabilities the served engine reports (`/qlm/v1/capabilities` and the run row), never by a checkpoint's display name. Refuse a view the engine does not report, and test it with a served checkpoint lacking that capability. |
| W3 | Workbench | Use Rust tokenisation, decoding and choices. Check case variants, ties, missing candidates, END and other spellings against CLI. |
| W4 | Delivery | Verify model, worker, configuration, population and scorer hashes. Refuse substitutions and incomparable runs, including misleading weight aliases. |
| W5 | Workbench | Verify request IDs, timeout, cancellation and atomic archives. Simulate stale responses and incomplete runs. Show unavailable metrics as unavailable. |
| W6 | Workbench | Rebuild against the merged engine, check link removal and exact restore, publish output and exercise the packaged client beyond hosted typechecking. |

## Debt-burndown register

The inherited inventory below preserves the original IDs, owners, evidence and source locations from [#218 at b80b438b](https://github.com/chrishayuk/qlm/pull/218). Locations and observations are historical. Verify each against current code. A historical exception does not grant permission today. DB-32 and DB-33 describe the previous review process. The current [guardian rules](guardian.md) govern new changes.

| ID | Original finding | Kind | Owner / milestone | Removal evidence |
|---|---|---|---|---|
| DB-1 | Producers calling `add_node`/`add_edge` directly instead of returning writes (17 sites) | parallel mutation path | engine convergence / E1 | no direct call outside `cycle::writes` |
| DB-2 | `map_err(to_string)` at contract boundaries (41 sites); `String` errors at `propose`, `run_cycle` | obsolete interface | engine convergence / E2 | typed errors to the boundary |
| DB-3 | `invoke_step` (`invoke/step.rs:350`) and `effects::apply` (`effects/mod.rs:174`) outside `run_cycle` | parallel execution entry | engine convergence / E3 | A3 shares operand enumeration and eligibility. Keep this open until both run through `run_cycle`; old entries deleted |
| DB-4 | Two `logsumexp` (`invoke/enumerate.rs:78`, `readout/mod.rs:84`) and duplicate decays. #234 (E4) deletes these and the inline softmaxes of `cycle/selection/reduction.rs` and `qlm-wgraph/src/address.rs`. Still in place, each returning a plain `Vec`: the softmaxes in `readout/linear.rs` (a fused fast path), `decoder.rs:159` and `:475`, `story/read.rs:306`, `attention.rs`, `sample.rs` and `slots/read.rs` | duplicate primitive | engine convergence / E4 | one implementation, zero differences or a declared refit: each remaining caller states its empty and unsupported meaning and moves to `linalg::softmax`; a fused path that stays has a parity test against it |
| DB-5 | Seven readers outside `Address`; decisions outside `Selection::apply` | parallel decision paths | engine convergence / E5 | per-reader parity or declared delta |
| DB-6 | Standalone spelling, slot and value transitions removed in candidate | Review on the combined revision. Spelling uses composed replay with [end-of-word refusal checks](remediation-322.md#standalone-end-of-word-refusal-db-6) | engine convergence / E6 | no caller holds state outside the composed graph. For spelling, also require atomic refusal and exact retry of word completion under edge and dense exhaustion |
| DB-7 | `replace: true` overwrite (`slots/mod.rs:340`, `compose/slot_edit.rs:212`), `move_slot` hand rollback, edge weight as clock | destructive write, legacy clock | semantic graph / S1 | field and `set_edge` deleted |
| DB-8 | Effects' `version_of`/`state_of` chain (`effects/state.rs`) beside slot versions | duplicate versioning form | semantic graph / S1 | one versioned-relation module |
| DB-9 | `entity()` first match (`cycle/writes.rs:195`), `Place::Entity`, `GraphWrite::Entity` | lossy identity interface | semantic graph / S2 | no caller; variants deleted |
| DB-10 | `QuantityState` from strings; `Source::Text` fallback when room is spent (`frame_state.rs:250,323`) | semantic reconstruction, silent fallback | semantic graph / S3 (Q-systems for the read) | typed refusal or explicit pending; fallback deleted |
| DB-11 | `said_result` argmax (`frame_state.rs:444`) | premature resolution | Q-systems / D2 | argmax deleted; downstream reversal passes |
| DB-12 | `numeric.is` written by `add_edge` (`frame_state.rs`) | identity outside the write plan | engine convergence and Q-systems / C1 + D2 | production writes through `GraphWrite::Identity`; old write and read deleted |
| DB-13 | Test-only deferred operator used as evidence (`cycle/selection/deferred.rs`) | transitional evidence | Q-systems / D3 | learned reversal on production input |
| DB-14 | Pooled operand mean, string role flags | bag of bits | learned navigation / L1 | ROLE-ADDRESS-001 passes |
| DB-15 | Word-keyed default numeric gate (`compose/numeric.rs:142-158`) | bag of bits | learned navigation / L2 | gate from addressed paths |
| DB-16 | Embedding-cosine reclassification; word-keyed continuation counts | bag of bits | learned navigation / L3 | stored-class test passes |
| DB-17 | `PolicyError::MissingSymbol` (`quantity/scorer/mod.rs:208`) and the `op_symbols` requirement | obsolete interface | learned navigation / L4 | unseen-symbol capability selected |
| DB-18 | The standalone array execution path (no token graph; `session.rs`) beside the composed graph path | parallel execution path | engine convergence / E3 | one execution path over the graph |
| DB-19 | `CountedGate.min_lam` (`counted_gate.rs:44`), kept for parity though the read's own `min_lam` is the one selection uses | dead parameter | engine convergence / E5 | field and its checkpoint key deleted |
| DB-20 | `NUMERIC_READ_MAX_EXPANSIONS` (`compose/numeric_config.rs:332`), a compiled bound instead of a caller-supplied budget | hidden default | engine convergence / E2 | the bound is checkpoint or caller data |
| DB-22 | Wildcard arms on `NodeKind` in matches that decide something, so a new kind passes silently | hidden default | engine convergence / E2 | every deciding match on `NodeKind` names each kind |
| DB-23 | D4 records a directed request per observed holder occurrence and class. Immediate and delayed effects name the same roles and pin identity revisions. Mention edits reserve cumulative work before rechecking incident live requests. Cancellation during the binding scan or application rolls the edit back. Deferred endpoint eligibility charges visited links and identity histories. Chained wakes and metering outside this edit remain open. The earlier #330 preview shifted local witness IDs in 7 of 25 graph-dependence records. Fresh IDs can also shift when ordinary bindings create request nodes. Compare roles and logical provenance across builds and require exact IDs on replay of one build | temporary bound on rule 5 | Q-systems / D4 | chained bindings resolve without new text under a declared per-call wake budget |
| DB-24 | D3's prior is the numeric scorer's weights, which carry N4's word heuristics | temporary exception | Q-systems / D3 | the prior comes from the role read (S3 + L1) |
| DB-25 | Read support nodes kept for the document's lifetime and never retired (S2b-1) | temporary exception, rule 6 | semantic graph / S2b | support nodes join rule-6 retention of read history in `selection/lifetime.rs`, with no fork |
| DB-26 | Cycle driver template dedup (`Dedup::Template`) discards distinct witnesses that share a template; counted as a cut in E7's `Completeness` | lost witnesses | Q-systems | equivalent pure applications grouped by a checked execution key, one execution and a witness per parent; `Dedup` and `CutBy::Dedup` deleted |
| DB-27 | `fit::embed`'s truncated SVD (`embed_svd`) attempts any working matrix that fits one allocation, with no caller-declared memory budget: a shape such as `(1, 2^40)` asks for 8 TB. Rule: engineering "searches and executions take caller-supplied budgets". Reason: the budget changes `embed_svd`'s arguments, which native-0a's driver is pinned to. Scope: `qlm_wgraph::factorise::truncated_svd` and `qlm.learn.embed_svd`. Tracking: #237 (guardian review 2c6314ab). | temporary exception, bounds | engine convergence / before any fit with a larger vocabulary than native-0's | `SvdBudget` declares `max_values`, and `embed_svd` with shape `(1, 2^40)` is refused typed under it |
| DB-28 | `fit::embed`'s PPMI count holds 16 bytes per token per offset with no declared budget (bounded by the corpus, not the shape). Rule, reason and tracking as DB-27; scope `qlm_block::fit::embed::ppmi` and `qlm.learn.embed_ppmi`. | temporary exception, bounds | engine convergence / with DB-27 | `PpmiSpec` declares the same budget, and a corpus over it is refused typed before counting |
| DB-29 | The `Mass` reduction with `Floor::None` (production in `quantity/read.rs`, `cycle/selection/deferred.rs`, `compose/session/evidence/steps.rs`) returns `[-inf, -inf]` for masses `[0, 0]` and NaN (as `Some`) for a NaN or negative mass: a row with no mass is not refused. Follow-up of DB-4 (guardian, #234 at 316472c4). | invented outcome | engine convergence / DB-4 follow-up | `Mass` refuses a row with alternatives and no positive mass, and a NaN or negative mass, as the score reductions do; tests at each production caller |
| DB-30 | `address::normalise` returns an empty address for a +inf score while NaN is a typed error. Follow-up of DB-4 (guardian, #234). | invented outcome | engine convergence / DB-4 follow-up | +inf is a typed error, as NaN is, with a test |
| DB-31 | `Reduction::RunningLogScore` on no alternatives is `None` where the other reductions return the empty distribution; the empty distribution is the intended meaning. Follow-up of DB-4 (guardian, #234). | inconsistent refusal | engine convergence / DB-4 follow-up | `RunningLogScore` returns the empty distribution on no alternatives, with a test across all five reductions |
| DB-32 | The hosted guardian-review check (`scripts/architecture/review.py`) triggers when a changed function's `name + '"'` occurs anywhere in `invariants.py`, so `test`, `run`, `text`, `entity` and `block` match cargo arguments and crate names, not registered invariants. It also requires an APPROVED review from a login other than the PR author, which one shared login cannot give. | false positive in a guard | owner decision; the fix's author cannot review it (guardian, 19 Dec) | `review.py` matches the (test binary, test name) pairs registered in `invariants.py`, including the last segment of a module-qualified name; no substring of the script triggers it |
| DB-33 | Temporary exception to the guardian-review check, until DB-32 closes (guardian ruling (a), 19 Dec). A PR may merge with that check red only when the guardian's comment at that exact head lists every triggering function and file and states that none is a registered invariant test. Never for a change under `scripts/architecture/`, `architecture.yml`, `architecture.rs` or `architecture_structure.rs`, except removal-only lines of `scripts/architecture/sites.txt` (`review.py` skips the register for removals and forbids additions, and `architecture_structure` checks removals against the code; guardian, 19 Dec). Never for an added line there, and never for a diff touching a registered test's body (that waits for an independent reviewer: #227). Each use is recorded here. Uses: #232 at 3a127408 (`test` in `cycle/types.rs` and `cycle/goal.rs`, `run` in `tests/cycle.rs`); #228 at 11151b2e (`operand` in `compose/numeric_step/frame_state.rs`, matching the registered test name `re_pointing_a_mentions_identity_changes_its_operand`; 11 `sites.txt` allowances removed, none added). #240 at 98f009f5: a registered test's body (`deferred_session::rare_witness_survives_live_pushes_edit_and_replay`, two lines `unk: 3` to `unk: None`, no assertion or input changed), cleared by an independent guardian at that head (ruling (b)); `session` in `tests/generate.rs` a false positive. #223 at 52e35086: `name` and `entity`, helpers in `quantity/holders_tests.rs`, false positives (ruling (a)). | temporary exception, guard | coordinator / guardian | DB-32 closed; this row deleted |
| DB-34 | `RefusalReason::Invalid(String)` carries every evaluated refusal as one string: a proposal that does not match the graph, a capability's own answer, a supplied operation's provenance, and a step that broke its declared cost. The last is a defect in the step, not an evaluation, yet it is counted as part of a complete search. Also `AluError::Undetermined` (an operand that is unknown and "may be valid once the unknown is determined") reaches `Outcome::Failed` and so `Invalid`: missing information counted as a failed evaluation, against rule 5 (guardian on #232). A refused clause selection write stops the push. This includes a clause probability underflowing to zero in `selection_weight(lp.exp())`. A zero selection edge also refuses a selected read. Engine must test long contexts and preserve the cause and the prior graph on refusal. `Operator::read` converts `ReadError::Write` to text, evidence reports an unread step and the graph retains no refusal record (#322). | obsolete interface (E2); lost pending state | engine convergence / E2 (typed causes, the cost contract); Q-systems / D4 (`Undetermined`, at `qlm-program/src/contract/outcome.rs`'s `alu_limit`) | Engine/E2 must preserve the typed write cause across the operator boundary, record it on the graph, and test retry without duplicate edges. Require typed variants per cause; a broken cost contract is a typed error that stops the cycle, not a refusal. **Exit test for `Undetermined`, failing today:** a cycle step applying a capability to an operand the ALU finds unknown leaves a pending record the cycle can resume when the operand is determined; it is not counted in `refused_by_kind` as evaluated, and `Completeness` does not report `Complete` on its account |
| DB-35 | `Invocable::apply_within`'s "stopped by the bound" flag is true for an unchecked step exhaustion (`StepBound`) and false for a contract's own per-call step allowance (`Classified::ExecBound`, since #232), so the two ways a program's own step bound stops it read differently to the numeric enumeration. Kept so the enumeration's `spent` test is unchanged. | inconsistent refusal | engine convergence / E3 | the enumeration reads `Classified` directly (Spent stops it, either step bound does not), and the boolean is deleted |
| DB-36 | The gate re-declarations of B2Y (mv16, mv16-id, mv16-s2b) add version budgets B2Y never had: in free generation B2Y-mv16 refused GEN-E story 125430 with a typed error ("slot version budget 16 exhausted: every occurrence of 33/10 is required"), where frozen B2Y on its own engine generates it. The refusal is correct (Retain, no silent fallback), but mv16 is not B2Y for long generation. | comparison validity | delivery / engine convergence | generation comparisons use frozen B2Y on its own engine (the owner's rule), or a result states why the re-declaration is equivalent there (e.g. no story refused); retention of versions no longer read makes 125430 generate within 16 |
| DB-37 | Two fit inputs disagree on END: `fit::relevance` (`inputs`) appends END to each sentence itself, while `BlockModel.states()` (the readout's states) takes each sequence exactly as given. A driver that treats them alike loses END silently: native-0a's readout had 0 END targets of 30,000 and never ends a sentence (FINDING-N0a-END-2026-12-19). | inconsistent contract | engine convergence | one declared rule for sentence boundaries across the fit inputs: `states()` either refuses a sequence without a final END or takes an explicit END policy, typed, with a test that a sequence lacking END is refused (or completed) the same way in both |
| DB-38 | Proposed for independent closure. Supplied `quantity.holder` changes now reconstruct through logical Token and mention keys. The joint-holder, namesake, reordered roles, evidence reversal and cold replay controls cover supplied evidence only. LI-2 remains open. Guardian on #223. | temporary exception, reconstruction | semantic graph / S3 | holder writes go through the session log, and replay of a session with holders is equal (a replay test with at least two holders and a namesake) |
| DB-39 | `RefusalReason::Undecided` (#225): an application with two retained equivalents, or undecidable eligibility, is refused and counted as a cut (`CutBy::Undecided`), so the search is not Complete. Honest, but temporary: rule 3 wants both equivalents kept, not the step refused. | temporary exception, premature resolution | Q-systems (with D4 pending work) | an application with two retained equivalents, or undecidable eligibility, gives a pending record or both candidates, and no `Undecided` refusal remains; a public-API (Python) test reaches the case once D4 can construct it |
| DB-40 | [Workbench local checkpoints](../../apps/workbench/README.md) store prior turns in Swift. With history enabled, `TranscriptPrompt.next` joins the preceding prompt, the engine's reply text and the new input with newlines. A reply that ends in END ends with the engine's line break, so the next prompt has two line breaks there; that is the text the engine was given before the join was shared (#309) too. Each turn opens a fresh Rust session. Workbench Chat does the same over HTTP: `Lane` joins the preceding prompt, the engine's reply text and the new input, and sends one `/qlm/v1/run` per turn. Earlier replies become observed text and graph edits are lost. | lost generated provenance and session identity | Workbench owns removal when the shared Rust API supports live continuation | Append and observe two turns on one live session. Verify that earlier replies retain Generated origin, new input retains Observed origin, graph edits survive and replay is exact. Delete the Swift prompt join and per-turn reopen in both places. |
| DB-64 | The [Workbench](../../apps/workbench/README.md) token-by-token **Models** page talks to its checkpoint through a second engine over standard I/O (`qlm rpc`), beside Chat's `qlm serve`. Runs and link removals use the shared `EngineClient` and give the same row over both (`ServerChecks`), but `session.open`, `session.replay` and `graph.explain` have no HTTP route. | a second engine process and a second transport | Workbench owns removal when the engine serves sessions over HTTP (#299, item 1) | With session routes on `qlm serve`, run the Models page's reopen, replay and per-token read checks over HTTP, with rows equal to `qlm rpc`. Delete `Worker` and its stdio transport. |
| DB-46 | Document and TokenGraph share an append. Public Graph::add still permits formless Tokens without a recorded cause, including the lift, CLI and Python entry points. | second writer, unresolved identity | Engine owner | the edge is written wherever a Token is written: every Token of every graph made through a public session or document has one form, or a recorded cause |
| DB-47 | An unfamiliar word that arrives as the shared unknown id has already lost its surface at encoding: with a closed vocabulary (`TextLayer::encode`), or pushed as that id. Its Token records `lexical.unresolved` and has no form. Under `document/1` `Read::bind_prefix` still enlarges the vocabulary of a cloned model instead. The remaining F1 gap. | lost surface at the boundary | Engine owner | an unfamiliar word reaches the push with its surface in acquisition and in inference: two absent words used twice each give two forms, no Token of the text is recorded as `shared unknown`, and `bind_prefix` is deleted |
| DB-50 | `qlm fit` over a finished checkpoint compares the held-out text only with the text its own request counts. It does not compare it with the texts the parent was made from, although the parent's provenance names them. Mixture weights fitted on text the parent has seen would trust the memory too much. Delivery makes this check by hand and records it. | incomplete check | Engine owner | text that something is fitted on is refused when it repeats a document, by id or by words, of any text its parent's sections were made from, with a test for each. Text that is only counted may repeat the parent's |
| DB-52 | The log-linear mixture of the exact memory (`mix::log_linear`) applies two constant weights at every position. It uses the shared `Reduction`, but it has no gate, no alternatives and nothing to commit, so `Selection` decides nothing in a model made of a base and an exact memory (del4-native-1). Passing it through `Selection` as it is would only rename it. | missing decision (condition 3) | Engine convergence | the choice between the base and the memory is made per position through `Selection`, from evidence read on the graph and with weights fitted in Rust; a held-out comparison with the two constants decides whether it stays; the constant mixture is then deleted from the format, or kept with that result recorded here |
| DB-53 | Each read of the exact memory checks the document's whole Token chain (`Graph::token_sequence`) to use its last few words, so the cost of a document grows with the square of its length. The check is what refuses a broken chain. It was already so before #293. | repeated work (rule 4) | Engine convergence | the chain is checked once per change of the graph and shared by every read at that revision; a broken chain is still refused at the next read; the counted nodes per read no longer grow with the document |
| DB-55 | Each push walks every node of the graph to find a word's form (`Graph::nodes_of`), and sums the length of every form's text when it adds one. So #296 adds to a cost per push that already grew with the document on main: 5.39 s of CPU time became 5.60 s for 4,000 tokens on n1-c4-base. The part that main already had is much larger and is not explained here. Not yet timed: a document with many different words, where the walk over forms is longest. | repeated work (rule 4) | Engine owner | a word's form is found through an index that the graph itself keeps and rebuilds from its nodes, with no map beside it; the same measurement at 4,000 tokens shows no CPU time above main's |
| DB-56 | An edit of a spelled word does not keep the replaced form. `edit_route.rs` looks the old word up by its id, which for a spelled word is the shared unknown id, so `retire_unused` is skipped. A word of the vocabulary does keep it. No test edits a spelled Token. | lost history of an edit | Engine owner | the edit records the replaced form itself, not an id; a test edits a spelled word, finds its old form retired and readable, and undoes and replays the edit |
| DB-57 | A node id is checked against the epoch it is stamped with, not against the epoch it was taken in. An id taken before a word edit and stamped with the epoch after it is read as an id of now, and can name another node, a Form included: no refusal is possible, because the number alone does not say when it was taken. Since #296 a word edit moves the ids of later Tokens in every model, not only where it changes the number of derived nodes. | stale reference read as current | Engine owner | an id can only be stamped by the engine at the moment it is handed out (`StampedNode` from every public method that returns a node, no public `GraphEditRequest::at` on a bare number), and a test that stamps an id of epoch 0 with epoch 1 cannot compile or is refused |
| DB-58 | Evidence (`PositionEvidence`, its decisions' `nodes` terms) and logged edits name nodes by a number that is valid only in its epoch. The evidence carries its epoch beside them, its candidates do not, so two reports can be compared only by reading each in its own graph, as the tests now do by Token position. | identity by position | Engine owner | evidence and edit records name each node by its logical key or as a `StampedNode`, and two reports of different epochs compare without either graph |
| DB-59 | B2Y's copy gate was fitted under `qlm-block/copy-read/1` (an unknown word matched every word that shares the unknown id) and runs under `/2` (it matches its own lexical form only). Its section predates the record of the meaning it was fitted under, so it reads as `/1` (`copy_read::FITTED_BEFORE_RECORDED`); sections written from #297 on record `fitted_under`, and the evidence shows it beside `runs_under`. Measured on B2Y (b2y-mv16-s2b) at every position, main 41217b03 against #297 (`examples/copy_identity_report.rs`): over the 747 gate prompts (240,781 positions), the `matched` feature differs at 9,244 positions of 640 prompts; no gate crosses its threshold; the row differs at 13 positions (7 distinct prompts, the svamp set counted in both lists), all with the gate open in both and lower by 0.012 to 0.016 under `/2`; the top word differs at none. Over 88 stories of story-fit 0 to 2,399 with two or more different unknown words (32,947 positions): `matched` differs at 76 positions of 31 stories, no gate crosses, no row differs. | fitted meaning differs from the running one | Engine owner | B2Y is retired, or its gate is refitted under `/2` and its section records `fitted_under`; then a section without `fitted_under` is refused, typed, and `FITTED_BEFORE_RECORDED` is deleted |
| DB-41 | Reuse v3 and rule search share occurrence_read. The destination mask is gone. The v1 codec still admits at most 64 tokens and retains a distinct search. See [reuse reconciliation](compose-reuse.md). | limited document length for rule search | Engine | Retire the older search and interpreter once the shared read passes frozen WRRU cases at document length. |
| DB-42 | The frozen sentences/1 policy can assign opening quotes to the previous sentence and split quoted questions from their attribution. | segmentation | Engine | Round-trip nested and unfinished quotations with a new text policy and refit the dependent models. |
| DB-43 | The base story session starts fresh at END. Earlier information reaches the next prediction through memory and graph reads. | cross-sentence context | Engine | Confirm transfer under earlier-fact edits and matched controls on independent families. |
| DB-45 | Block and story generation have loops alongside composed generation. | duplicate implementation | Engine | Route generation through the composed loop with parity and remove the duplicates. |
| COMPOSE-producer | The registered native fit takes policy limits from the clause writer. Generic Result consumption is a supplied fixture. | restricted acquisition | Engine | Fit and reload a second producer through the same contract with causal edits and unchanged unrelated rows. |
| COMPOSE-identity | The selected reader emits one outcome per eligible form. Multiple occurrences in a node share its weight and shared forms across nodes receive no bonus. The token witnesses remain on the graph. The slot fit of the fitted evidence (COMPOSE-006) is a vocabulary-row quantity: equal words share one value whatever their occurrences or referents. | lost identity (equal forms pooled at the final read) | Engine | Replace form-level reduction only after a separately acquired reader distinguishes equal forms under a single occurrence edit, with replay, unaffected parity and bounded cost. |
| COMPOSE-cost | The experimental clause writer can keep a selection for every position. Candidate count and graph budgets constrain it. A refused write stops the push without a graph marker (DB-34). | unbounded cost (full rescans) | Engine | Measure the retained edges and peak cost on the release population and replace the full rescans when incremental updates give identical results on edits. |
| DB-61 | Native scalar objectives now own the selected fit’s bracket, convex slope and ordered grid choices. Its clipped comparison shares the native solver with an explicit plateau policy. Selected fits report observed positions. [Guardian at 7dbc9f35](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7971230004) reproduced nine frozen refits and 1000 predictions. [Guardian’s final assessment](https://github.com/chrishayuk/qlm/pull/334#issuecomment-7974630031) confirms the original exit on the 87bd557b plus 12f372ef preview. Repeat on the integrated candidate. | parity pending | Engine | Require equal COMPOSE-005 records, table and generation under the combined revision. |
| DB-62 | No experimental capability is admitted into a delivered model. The reuse read (`occurrence_read` v3), the clause writer (`clause_read`, semantics clause-read/2), the selected read (`selected_read`) and its conditional evidence (COMPOSE-005) are machinery only: del4-native-1, n1-10x-1, n1-c4-base and b2y-mv16-s2b have none of these sections, and a checkpoint without them predicts bit for bit as before. The conditional evidence's predicate kinds are a closed Rust enum (`selected_read::Predicate`): its thresholds and strengths are supplied data, but a new observable is an engine change, so it does not show a capability acquired without changing Rust. The reuse read's path types and gate inputs are supplied declarations read by one evaluator (`declared`, [declared-features.md](declared-features.md)), and a policy may add declarations as data. Its two shifted controls (`Path::control`) are the one exception: the same declaration read at a neighbouring candidate, kept because two pinned refits (`2-full`, `7-control_b`) replay them. | not admitted (machinery only) | Engine owner; admission by Delivery | a read is admitted only into a named model, by Delivery, after it passes a bar frozen before its fit (held-out quality, generation repeats, loops and missing ends no worse than its base, causal controls); until then no delivered model lists its feature. The shifted controls leave when the owner decides whether those two refits are archived or reproduced. The table from a path or gate name to its declaration (`Path::declaration`, `Input::declaration`) is a supplied default compiled into the engine: when every checkpoint with a reuse policy carries its declarations as model data (version 5), both enums and both tables are deleted and a policy without declarations is refused |
| DB-63 | The clause read's checkpoints fitted before the section recorded its semantics (cf8f061f and its children) were fitted under clause-read/1, which shared the words out itself. They are refused at load (`NativeRefusal::FittedUnder`), not run as writers, and kept as history; the COMPOSE results measured on them are reproduced on a writer fitted again under clause-read/2. | historical checkpoints refused (no compatibility path) | Engine owner | none: the refusal is permanent; the row records which results moved to which checkpoints |
| DB-66 | Operator::requirements declares the minimum allowance and persistent node growth. Session construction and frozen-parent candidates use the same aggregation. The three fit paths, example and benchmark no longer override it. The unplaced candidate can be any distribution operator. [Guardian at 7dbc9f35](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7971230004) reproduced nine frozen refits and 1000 predictions. Repeat on the combined candidate. | verification pending | Engine owner | Before merge, require exact COMPOSE-005 reuse, clause and selected fit records at the reviewed source and independent checks. The structural visitor excludes bench Rust. Run the parity benchmark explicitly. |
| DB-67 | Only graph preparation computes positive-depth spans for nonempty histories. Copy and reuse, including reuse fitting, require current stored spans. Review cold parity and invalidation independently. See DB-73 for storage and review limits. | two copy mechanisms | Engine owner | one relation over occurrences (the matched stretch before a witness, its length and whether it crosses an end) is written once on the working graph and read by both; the copy read's rows and the reuse read's runs reproduce bit for bit through it, and the second computation is deleted |
| DB-65 | Exact log memory, masks, evidence, selected additive contributions and probability mixtures share ordered proposal admission and application. Evidence retains running log-add order. Clause scores and branch members use shared reductions. Eight mixture policies remain at 3964c6f4 ([recount](recount-322.md)). The reuse gate still supplies odds. The same member normalisation and scatter now settle fixed and gated branches. A fixed branch preserves its mass while a gated branch can change it. | parity pending | Engine | Reproduce exact and selected rows against 138059bf, including evidence and edits. Remove the remaining separate branch decision after the same gate. |
| DB-68 | #322. Reuse gate and two-branch choice, clause choice and fixed redistribution remain distinct policies. Equal eligible scores still prefer the lower vocabulary ID. Reuse Path, gate Input, clause Evidence and selected Predicate are closed vocabularies. Reuse's two are now supplied declarations read by one evaluator (`declared`). Clause Evidence is the second candidate: its candidates are groups, not forms, so it needs two additions to the declarations, an anchor at any node a membership reaches and a count through two relations. | decisions and supplied features | Engine | One selection contract for fixed and gated proposals with equal member rows, gate odds, totals, interventions and replay. Test ties under row permutation and review the tie policy. Add a graph feature through a bounded fit request without editing a Rust enum. |
| DB-69 | #322. Clause and reuse losses share ordered chunk aggregation. The clipped comparator uses the native solver. Native, value-table and decoder fits all call the shared `descent::optimise` driver. The decoder has no private iteration or backtracking loop. Projected damped Newton, Cholesky Newton and L-BFGS retain distinct directions and acceptance rules. | fit loops | Engine | Migrate to shared fit contracts, preserving chunk order, slope, stop reason, cancellation and fit records. Delete the remaining private loops. |
| DB-70 | #322. Composition checks vocabulary agreement, but `ClauseRead.rows` and `SelectedRead.rows` remain public at 3964c6f4. Token IDs still bypass form resolution in six reads. Include the K address key in the audit. Its lexical kind indexes the frozen vocabulary by the bare Token id after 92174c0d. A TokenSet changes the key while a Form-only edit leaves it unchanged. The working graph occurrence index uses the block convention END = original vocabulary width minus one, even with extended inputs. Clause and reuse count END markers instead of following sentence links; the declared features' `Segment` reach and `Boundaries` measure (`declared/mod.rs`) count the same markers, a structural unit hidden in the engine. A declaration can now name a membership relation in their place (`Reach::Together`, `Reach::Group`, `Quantity::Groups`, `Measure::GroupsAfter`; `sequence.in_sentence` is one such name), read from the latest Token; the named types still use the END forms. Exit, accepted by the engine owner on 27 Dec and owned by Engine: the session writes one fact for the pending position, an edge to the open Sentence, where `begin_sentence` writes the node; rewinds and edits keep it and replay reproduces it. In the same PR the named types are redeclared along `sequence.in_sentence` with values proved equal bit for bit, and `Segment` and `Boundaries` are deleted. Whole-sequence scans recur per position. The selected policy retains a compatibility field. The form edit relabels in place to preserve incoming and outgoing order, while remove and append changes that order. Engine must prove both orders after undo before replacing the relabel operation. | addressing and state | Engine | One resolver and sentence traversal, bounded incremental updates with equal full rebuilds on edits, measured cost at the token limit, no compatibility field after migration. |
| DB-71 | #322. Python callbacks still decide cycle goals and scores. Codec-1 prefix binding differs by interface. Base-only story sessions and benchmark decoding retain separate sampling behaviour. | interface divergence, see PY-07 and PY-08 | Engine | Remove callable decisions, prefix workaround and benchmark loop. Same Rust sampling decisions, stops, unknown handling and distributions in CLI, HTTP, benchmark and bindings. |
| DB-72 | #322. Working graph still carries the WG-001 lift prototype. | duplicate graph responsibility | Engine | Delete dummy lift arguments and isolate historical fixtures. Exercise END, node budgets and open-region refusal without panic. |
| DB-73 | Removed the private occurrence index and mutex. Two typed edges per Token and two attributes on the first allocated Token describe the active projection. StateBudgets bounds the edges. RUN_VALUES bounds scratch. Long-prefix cost and replacement remain under review. | temporary graph cache, see DB-67 | Engine | Replace the cache with a bounded addressable graph relation, account for retained storage and transient reads independently, and prove identical copy and reuse rows through edits and reconstruction. |
| DB-74 | #334. The shared target of two observations triggers repeated endpoint validation and covering scans. All eight edits on the one-to-four holder fixture at 12f372ef exceeded 602 reads. [Relation-directed admission](remediation-322.md#relation-directed-admission-of-shared-target-edits) brings all eight within the same allowance. Proposed for independent closure. Eight holders still exceed it. [Measured outcomes and bounds](remediation-322.md#shared-target-edit-admission). | bounded refusal under DB-23 | Engine | Admit all eight within the unchanged ordinary ceiling, verify equal outcomes across every duplicate position, exact history and replay, atomic one-short refusal and cancellation, with a per-edit bound for reads and scratch. |
| DB-75 | #334. [Ordinary slot eligibility and head checks](remediation-322.md#ordinary-slot-dependency-visits-db-75) now debit the remaining allowance in apply and settle. See the [admission regression and controls](remediation-322.md#admission-regression-in-352-through-358). Review residual structural bounds for ranking and support. The original reader also collapsed walk failures into Dependency. The correction preserves the eligibility error. Include the reverse state_of inspection for unexamined focus and exclusion tokens. Mention-edit admission checks arithmetic separately from ordinary admission. [Reversible mention edits](remediation-322.md#bounded-undo-for-mention-edits-db-75) report attempts separately. [Mention-edit writer visits](remediation-322.md#cumulative-writer-admission-on-mention-edits-db-75) now share the edit allowance. Check the remaining planning, index and finalisation work. | incomplete physical accounting | Engine | Meter physical visits and peak scratch in apply and settle, including misses, preserve each failure cause and prove exact, one-short, cancel and retry on direct and scored pushes without increasing production limits. |
| DB-76 | #341. The original implementation kept two indexes. [Resolved slot data](selection.md#resolved-weights-in-the-model) now stores one executable weight per address with aligned provenance. Proposed for independent review. | duplicate slot index and slot-specific override policy (B1.2) | Engine | Keep one resolved weight per address in the section or make both gates resolve fitted evidence by one data rule. Drop the duplicate runtime index. Require exact replay after round-trip, including a fitted zero, count-only keys and unseen keys. |
| DB-77 | [Ordered operand uses](remediation-322.md#ordered-operand-uses). Pure template compilation used the physical declaration index to break ties between equal producers. Proposed correction ranks them by first use from the result. | A template ID alone still cannot recover the producer occurrence behind an operand. | Engine | Require identical emitted programs under reference-preserving permutations. Preserve distinguishable uses after reload and an edit. Keep the full graph for editing. |
| DB-78 | [Program read](program-read.md). END does not distinguish a program that finished from one that gave up, and END takes more than half the mass. A program that gives up becomes a confident end, against principle 5. This blocks any delivered model from using the form. A read has one flat program, and runs it again for every word. | supplied programs only, not admitted into a delivered model | Engine | A declared outcome separates the two, and a program can call a capability under the same contract. Reproduce the frozen populations exactly. |
| DB-81 | One graph edit is described by three parallel enums: `GraphEditRequest` (`compose/edit_request.rs`), `GraphEdit` (`compose/graph_edit.rs`) and `LoggedEdit` (`compose/reconstruct/mod.rs`). Each variant is matched again in `keyed`, `logged`, `apply_request`, `resolve_epoch`, `request_of`, `same_outcome` and the JSON and node lists. Audit of 26 Dec 2026 at 02d097c9 | production dependency: duplicate description of one edit | Engine | One edit type with the request, the execution and the replay record as views of it. Request, execution and replay stay distinguishable. Exact replay on every edit test |
| DB-82 | Module loop: `cycle` and `slots` import the step budget types (`StepAllowance`, `StepCosts`, `StepLimits`) from `compose`; `cycle/writes.rs` imports the version vocabulary and `SlotRetirement` from `slots`; `correct` and `token_graph` import selection arithmetic from `cycle`, which imports `slots`. Audit of 26 Dec 2026 | production dependency: inverted module dependencies | Engine. Waits for LI-15 and DB-79, which change the same files | `cycle` imports neither `slots`, `quantity` nor `compose`, checked by `architecture_structure` |
| DB-83 | `score_story` (`story/session.rs`) reimplements the filters, decay and correction order of the story session's `with_readout`. Callers: the CLI's `block story` and Python | historical compatibility: second story fold | Engine | Deleted with the story corrections when formats 1 and 2 leave `main`, or reduced to a loop over the session |
| DB-84 | Three inspection paths. `Session::inspect` is the one composed sessions use. `Model::explain` and `Provenance` with `model/intervene.rs` serve the CLI's `block` commands and Python, and refuse a model with more than one read (`Model::single_read`), B2Y included | research-only: parallel inspection | Engine | One inspection, provenance and intervention path over the composed session that works on every model `main` loads. The owner asked on 26 Dec 2026 that native inspection, provenance and intervention be kept where research needs them |
| DB-85 | `model/routing.rs` holds array candidates and routing (`candidates_at`, `candidates_with`, `route_at`) beside the Token graph read. Callers: Python, benches, tests, and the session's array prefix under the test feature `reconstruct-fault`. Raised by Guardian on #396 | research-only: second routing implementation | Engine | No caller outside tests, then moved under the test feature or deleted |
| DB-86 | Compatibility loaders with no stated removal condition: `numeric-read/1` (`sections/numeric.rs`, `sections/model.rs`), the slot `"learned"` layout resolved at load (`sections/slots.rs`, `slots/resolved.rs`), the ignored key `bind_said_results` (`compose/numeric_config.rs`) and derivation identity v1 beside v2 (`quantity/derive_cycle.rs`) | historical compatibility | Engine | Each is deleted when no model that `main` must load (rule 10) needs it |
| DB-87 | Public items with no production caller, kept by tests or Python only. Tests: `ScoredGoal`, `commit_binding`, `binding_at`, `version_at`, `declare_relations`, `read_support`, `status_in`, `reject_result`, `cycle_scorer`, `records_from_chain`, `write_composition`, `with_form_limits`. Python: `EffectTransform`, `DenseTransform`, `TypeGoal`, `ComposeConfig::from_json`, `invoke_rows`. Found by name search on 26 Dec 2026, so a common name may hide more. #396 (merged at e4445249) deleted the three with no caller at all | research-only and test-only interface | Engine | Each has a production caller, or is no longer public, or is deleted with its tests |
| DB-88 | Small numerical kernels written more than once: row vector times matrix (`qlm-wgraph/src/linalg.rs`, `state_read.rs`, `role.rs`, `interact.rs`), dot product (`evidence_read/compute.rs` beside `linalg.rs`), pooling by value (`quantity/derive.rs` and `quantity/graph.rs` beside `OutcomeMass`) and the stop probability of `ScoredGoal` beside `select::logistic`. Some copies skip zeros. DB-4 covers the softmaxes | production dependency: duplicate primitive | Engine | One kernel each, with a bit-for-bit comparison before a caller moves |
| DB-90 | From #398: before a demand is published, `retry_fits` (`invoke/scoped/contract.rs`) runs the retry once through `call_read` on a stand-in. The trial is at most two machine steps over a frame of at most 128 cells, but it is not debited from the step allowance, and every failure of the trial is reported as insufficient capacity, whatever the executor said. Raised by Guardian on #398. DB-80 is held by the engine owner for a separate finding | production dependency: uncharged work on the write path, and a collapsed refusal | Engine | The trial debits the step allowance with exact and one-short limits, as DB-79 requires of the slot reads, and the refusal carries the executor's own reason |

Historical deletion claims requiring recheck

| ID | Change | Evidence |
|---|---|---|
| DB-7 | #221 (S1-1) | `GraphWrite::Edge.replace` deleted (`Graph::set_edge` remains, used by the deferred fixture, tests and the Python graph: a direct overwrite outside C1, still DB-1); slot clock moved off edge weights (`slots.clock` attribute); `RetirementReason::Overwritten` deleted; mv16 gate PASS |
| DB-8 | #224, #226 (S1-2, #226 pending review) | Effects' private `current_node` scan, `chain_len` and the `is_version` filters replaced by `versions::{value, current_of, history}`, with relations declared at build; #224 fixed `is_current` for rejected nodes |
| DB-11 | #217 (D2) | `said_result` argmax deleted; `said_results` keeps every held witness; typed `Unsupported` and `Room` refusals; the weaker-wins downstream reversal is still open (#223) |
| DB-12 | #219 (C3) | `numeric.is`, `MENTION_IS` and every direct edge on it deleted; one `GraphWrite::Identity`; every reader goes through `cycle::identity`; gate-mv16 0 differences |
| DB-1 (part) | #213, #222 | Spelling's nodes (#213); quantity records, Results and candidates, and the invoke steps' Results (#222): 75 → 64 direct mutation sites in `qlm-block/src` |

## Current state (18 December baseline, updated through b18bc928)

Delivery froze DEL4-base-3 on ef9570a (#193) with the unchanged B2Y checkpoint.
The shared scorer followed in #194 (4f7215a). Delivery qualified DEL4-base-4 on 4b220e6
after #201. The table covers #195 through #204. These changes did not refit the model.
The integrated base-4 qualification included 301 arithmetic and 41 story crosscheck lines,
340 replay matches, 46,313 derivation matches and 328 graph interventions.

| order | PR | what the code now does | what it does not do |
|---|---|---|---|
| 1 scoring evidence | #195 | `quantity::scorer::Evidence`: one arithmetic for a derivation's score and its terms, checked bit for bit (`Evidence::check`). `ReadPolicy::evidence`; `invoke_rows` with `EvidenceCaps` (req 40) and a typed `RowsRefusal` | A caller policy in a Rust fixture gives no terms and is refused. Refusals become strings at the Python edge |
| 2 admission | #196 | One admission routine (`qlm_synth::compose::admission::admit`): canonicalise, verify by `exec` on the caller's cases, commit only if valid. `from_program` and Python `promote_program` record acquisition provenance (`provenance_id`), checked on load. `write_sections(numeric_read=, replace=True)` names capability ids, resolved against the library; dangling ids are a typed `NumericConfigError` | The acquisition record is the caller's statement. Admission is a functional test, not formal verification |
| 3 historical evidence | #197, #204 | `ComposedSession::evidence(position)` replays the prefix into a disposable graph and reports each step's terms; `next_with_evidence()` observes the ordinary live read with no replay (Python both). Block, story, numeric (engine policy), copy, exact and evidence-read terms are checked bit for bit | See "Traceability gaps" below |
| 4 addressing | #198 | One policy module (`qlm_wgraph::policies`: `Bilinear`, `Typed`, bounded `Walk`, `Preceding` for the exact memory's context) for the composed reads. Effects bind a number to its graph node (`EffectNumber::Node`) and record `derived_from`. Proposal and application share one operand check | Mask evidence, the evidence read, the counted gate and address table, comparison and both question-frame finders are not `Address` implementations. Story addressing (A4) is open |
| 5 selection | #199 | Six ordered `Reduction` forms (`cycle/selection/reduction.rs`) shared by mix, the evidence read, spelling, derivations and explanation | Shared arithmetic, not a shared decision (see condition 3). Deferred commitment exists only as a `#[cfg(test)]` probe |
| 6 identity | #200 to #203 | Principles §2.7 and the audit. Walk witnesses (`Walk::paths`, refuses rather than truncates). Slot offers keep node identity until projection; `slots.read` writes one edge per supporting Entity (`slot-step/2`); a word-keyed slot write is refused when the word has more than one Entity. ADDRESS-MIN acceptance tests (#201, supplied graphs, no engine change) | Production still creates **one Entity per word** (`cycle/writes.rs`: created only if none exists), so namesakes occur only on graphs built by tests. Legacy slot writes overwrite. See #210 below for bounded span history. `SlotView::paths_from` has no production caller |

Also on main since 13 December, and stale in the sections below:
- **Atomic requests.** A failed composed request rolls back to the committed transitions
  (`compose/session/log.rs`, `checked_transition`). Only a panic or a failed replay ends the session.
  A1 refuses a log shift before adopting replayed history. The missing WordStart test injects a fault.
  A natural trigger has yet to be demonstrated. A5 uses one graph mutation revision for the duration
  of a request, including type interning and writes inside regions. The revision is local bookkeeping
  and does not participate in replay equality. See the [fault tests](../../crates/qlm-block/src/compose/session/integrity_tests.rs).
- **The `Document` holds only the graph.** Its word stream and `seen` index are gone; tokens are read from the
  Token nodes.
- **The story's stores are caches of the graph.** On the graph path, `StoryState`, the admitted memory, the story
  read's candidates and the decay sums are rebuilt from Token nodes and compared whole (`story/session/index.rs`,
  `check_indexes`). On the graph path, first-pass states and role filters are node rows.
- **Every composed step runs on the cycle.** This includes spelling and the numeric read (`StepOperator::Spell`,
  `StepOperator::Numeric`), and numeric derivations run on `run_cycle` (T1.2c).
- **A native read policy.** `TemplateScorer` implements `ReadPolicy`. composed Python sessions require the native scorer.
- **Contracts on Capability-node and invoke candidates.** They are checked (`ModelLibrary::under_contracts`). A
  numeric read with no ALU operations derives through its capabilities or not at all (tested). There is no named
  acquired-only mode.
- **Model identity of `with_*`.** A model changed in memory has its own identity (`Model::derived_from`).

### Five decisions and the completion test

[Principles §2.8](principles.md) landed in #207. Address, Extend, Select, Commit and Retain are
distinct decisions over one graph. The change was documentation only. All six conditions below
must pass in ordinary production execution before DEL4 qualifies. The current count is zero complete,
four partial and two unmet.

### The DEL4 promotion conditions, by the code

The owner's bar (16 December): when all six hold, freeze, benchmark and keep DEL4 regardless of performance. This is a reading of the code at
16be77c, not a reviewer recount.

| condition | state | evidence |
|---|---|---|
| 1 one authoritative working graph | **partly** | A composed session's Tokens, Sentences, slots, spelling and numeric read share the document graph. Effects can use that graph when explicitly invoked. Authority is the graph plus the committed-transition log (`compose/reconstruct/authority.rs`); slot versions and identity revisions carry history subject to retention limits. Incremental sessions require bounded Token graphs. Batch execution and fitting retain array kernels |
| 2 one execution model | **partly** | Composed distribution steps and numeric derivations run on `run_cycle`, with one refusal rule (`Invocable::classify`). `invoke_step` and `effects::apply` still run outside the driver. The `prepare` and read-phase writes bypass `apply_writes` (`ComposedSession::last_writes`). Errors are `String` at `propose` and `run_cycle` |
| 3 one addressing and selection framework | **no** | Six readers implement `Address` (block attention, Capability nodes, copy, spelling, slots, exact memory); six do not (above). `Selection::apply` decides only the gated families (copy, value, Boolean, after-answer, in-word, slot). Exact memory, mask evidence, the evidence read, spelling, the derivation softmax, `said_result` and the counted gate's λ decide outside it. Distribution steps run in a fixed order with a beam of one. The exact memory that format 3 admits (#240, `sections::NATIVE_READS`) now addresses its context: a set of Token nodes from `Preceding`, which its evidence names, with bit-identical predictions. That meets this row's former exit test (#293). Its mixture still decides nothing (DB-52), so a model that uses it does not count toward this condition, and its record says so. Each further read added to `NATIVE_READS` is reviewed against this condition. Owner: engine convergence |
| 4 no independent semantic stores | **no** | Audit mutable selector state in `ComposedSession.policy` separately from frozen scoring parameters. B5.8 is pending independent verification of composed-only transitions. Other concerns include collection state (research Python only); reconstruction of derived caches. Value traces, `read_log` and `graph_edits` are reports beside the graph |
| 5 every prediction traceable and causally editable | **partly** | See "Traceability gaps". Edit regressions exist for tokens, slots and graph relations (`tests/cases/`) |
| 6 capabilities acquired without engine change | **partly** | Admission, checkpoint, load and execution need no engine change. Selection stops: the numeric scorer refuses a capability whose name has no fitted `op_symbols` entry (`PolicyError::MissingSymbol`), and the fitted `capability-address/1` section is loaded but read by no composed session or `qlm run`. The Python admission test reuses the symbol `ADD` |

### Traceability gaps (condition 5)

- **Reported gaps.** After #208 the observer reports unsupported mask evidence, spelling and
  other operators. The base readout and active value, Boolean, after-answer, in-word and slot
  projections still lack full term verification. Reporting missing coverage keeps it visible.
  See [evidence handling](../../crates/qlm-block/src/compose/session/evidence.rs).

- **Historical evidence** is reconstructed by replay, not read from live state.

### Other open items, verified at 16be77c

- **The array read path** is no longer a live choice: `Session::new` and the batch kernels build a Token graph, and
  Python `BlockModel.session` refuses any `read_path` but `"graph"`. The session's array prefix is compiled only
  under the test feature `reconstruct-fault`. `model/routing.rs` still holds array candidates and routing for Python,
  benches and tests (corrected 26 Dec 2026).
- **The capability address in the composed session**, and an invoke stage naming capability ids (`StageConfig` is
  Exact, Evidence and Slots only). `ComposeConfig::from_json` still cannot name ids; `write_sections` can.
- **Statistics fitted outside the engine:** value-gate counts (`CountedGate::from_counts`), the Boolean answer table,
  the numeric read's templates and weights.
- **Three invocation contexts** (graph-native-audit.md): `invoke_step` (Python only), `run_cycle` with counted
  binding and the capability address (Python only), and `run_cycle` with exhaustive binding and a policy hook (the
  production numeric read).
- **Python surface, updated after #211.** Composition imports remain transitional. The public Python
  session exposes the [`broken` property](../../crates/qlm-python/python/qlm/session.py).
- **Learning:** no change since 12 December. The `fit/` modules (attention, values, interaction, story read, HMM,
  reads) keep their class B credit ([credit-audit.md](credit-audit.md)); no new mechanism adds credit.
- **Explicit bindings and span history (#205, #210).** As-of reads work with supplied identities.
  A positive `max_versions` enables bounded history on ordinary writes. At capacity, main retires
  the oldest occurrence without checking dependencies. A count alone cannot distinguish a
  snapshot before the first binding from a retired interval. Legacy checkpoints still overwrite.
- **Offer lifetime (#209).** Expiring one offer protects shared Results reachable from other live
  offers. The production numeric read defers commitment and retains competing producers on observation. Learned reversal remains open. See the [D1–D3 tests](guardian.md#deferred-commitment-across-steps).

### Production convergence backlog

These are acceptance requirements. Each change needs independent source review, ordinary session
evidence, causal edits with reversal and unrelated controls, and qualification of the exact revision.
Record checkpoint, engine binary, configuration and population hashes separately for each result.

1. **Graph semantics (1, 4, 5).** Protect live dependencies during bounded version retirement.
   Verify ordinary span history and shared offer expiry together. Construct weighted mention-to-entity relationships from input. Multiple
   namesakes and unresolved mass must survive observation. Keep jointly true facts distinct from
   mutually exclusive readings. Check the exact source, direction, path and revision after settlement.
   Resolve version validity before filtering inverse queries. Reject stale derived dependencies even
   when the answer is unchanged.
2. **Execution and decisions (2, 3, 4).** Move standalone invocation and effects onto the cycle, route prepare
   and read-phase mutations through the checked write plan and carry typed refusals to the boundary.
   Before migrating the outstanding readers and decisions listed above, extend the shared contract.
   A candidate needs an occurrence identity, eligible scope and snapshot, directed witnesses and
   dependencies. Keep immediate prediction, extension utility and retention value independent.
   Record observation, reweighting, commitment and retirement separately. Project output weights
   only while preserving the references needed for subsequent work. Bound fan-out and report refused
   work. Test extension and retention independently with matched budgets and test transfer with frozen parameters.
   Quarantine standalone semantic stores. Frozen parameters may stay in checkpoint tables.
   Mutable decisions must be recoverable from graph state and the committed transitions.
3. **Observability and acquisition (5, 6).** Account for every contribution, then verify the mask,
   base readout and spelling arithmetic. Check identity-dependent projections using stored witnesses.
   Keep the block session default and transitional composition imports unchanged pending explicit
   API migration. Session health is available through #211. Use graph-addressed capabilities in composed selection and
   fit the required statistics in the engine. Test a new operation without borrowing a known symbol.

**Integrated acceptance scenario.** Feed ordinary text describing two people named Lily, one with
three apples and the other with five pears, then Tom giving the first Lily two apples. Supply neither
graph facts nor answer destinations. Require distinct identities, directed ownership and transfer,
the earlier three and current five, isolation of the other five, and persistent alternatives while
a referent is unresolved. Check ordered operand identities, independent acquisition and use of the
operation without an engine edit, complete evidence and replay. Edit the first quantity, verify all
dependent results and untouched facts, then reverse the edit. A correct token alone cannot pass.
This scenario supplements the six conditions. It has no registered passing result.

### Lost-identity register

Owner directive, 18 December 2026. A graph-native **engine** is not yet a graph-native **language model**. The model
needs predictions that depend on graph structure. This register tracks every mechanism that loses a distinction a
later read needs (classes from [graph-native-audit.md](graph-native-audit.md)).

**Closure.** An entry closes only when its replacement is active in ordinary production execution **and** a matched
intervention shows the dependence: change the relationship while holding the words, values and parameters fixed,
and the appropriate prediction moves, with unrelated predictions unchanged. Bit-identical graph and array paths
establish neither dependence nor independence, because two implementations can compute the same
relationship-dependent function.

**Aggregation is not loss.** Several graph paths may legitimately add to one predicted word, so deduplicating
outputs is a recoverable projection while later computation can still tell the paths apart. It is a loss only when
the next computational state cannot.

**Counts** L-identity **15 open** (11 at review baseline 1db62eb1, plus LI-12 to LI-15), 0 closed. Authority fallback **1 open**. L-history
**11 open**, 0 closed. The 18 December evening code review found 9 candidates:
- **4 new entries** (LI-6, LI-7, LI-8 and F-1) and **1 expansion** of LI-2 to include disconnected ownership (N7)
- **2 merged into existing entries:** N1 into LI-1, N4 into LI-3;
- **1 under investigation:** N2;
- **1 withdrawn on recheck:** N6.

The N ids are kept so that each finding stays traceable.

Each entry is rated at three levels:
- **built**: the infrastructure is implemented;
- **active**: it runs in ordinary production;
- **causal**: a matched intervention has demonstrated the prediction improvement.

Priority is the owner's (18 December): critical, then high.

**L-identity** (the distinction was never represented):

| id | priority | mechanism, where identity is lost | production use | replacement | closure evidence required | built / active / causal |
|---|---|---|---|---|---|---|
| F3 | high | Slot focus, exclusions and position follow the sequence. Allocation still determines pending binding scope in SlotView::sentence_of (slots/mod.rs), resolved support inspection in slots/support.rs, earlier places in cycle/writes.rs, expected words in compose/reconstruct/replay.rs, positions in reconstruct/identity.rs and spell_step.rs, newest token in numeric_step, steps.rs, read_log.rs and graph_edit.rs, standalone document tail lookup and binding rank. I2 covers deferred request evaluation in NodeId order and the projection anchor and depth on the first allocated Token. | Compare both request creation orders for one holder and class. Permute Token allocation under fixed directed order and compare copy, reuse and pins. Complete permutation remains open alongside F1/N-D | Engine owner migrates remaining consumers to checked membership and successor paths | Relabel all nodes including identity, numeric and slot nodes with outputs bit-identical, then change only a relevant link and verify the directional effect | partial / partial / block only |
| LI-1 | critical | **Construction by word removed in C1.** Slot settlement constructs Entity nodes and writes mention candidates through the identity policy. The first-match reader and Entity write shortcut are gone. Lexical proposals still depend on labels | composed slot settlement | learn proposals over occurrences and directed relationships (semantic graph owner) | ordinary text introduces two namesakes, and rebinding one moves only that referent's predictions | yes / yes / open |
| LI-1a | critical | **Label-only reads.** SlotView::referent can take the sole labelled Entity without an identity edge. Ambiguous labels refuse. Slot focus now blocks substitution after head loss when state_of still identifies an identity revision. A detached focus alone supplies no start. Malformed revision relations propagate a history error. A live start with a detached co-focus or exclusion refuses because the missing exclusion could admit a previously forbidden Entity. Pure label reads and loss of all ownership evidence remain open | slot reads without a resolved mention | require an addressed mention or explicit Entity for a semantic read (semantic graph owner) | remove the identity edge and verify a namesake cannot supply its value, even with one label left | no / no / no |
| LI-1b | high | **Word-addressed edits.** set_slot and move_slot still accept a word key | composed slot interventions | target occurrence or Entity IDs through the same constructor (engine owner) | separately edit two equally labelled entities, replay and invert each edit with the other entity unchanged | no / no / no |
| LI-2 | critical | **Quantity roles are missing in production.** `quantity/holders.rs` reads supplied graph evidence. Ordinary numeric input still lacks the holder, unit and event writer and a production read through these relationships | the numeric read, in every composed numeric checkpoint | Quantity occurrences linked to holders, units and events through `role:<i>` edges, written with the mentions | ROLE-ADDRESS-001 arm C; the integrated scenario | no / no / no |
| LI-3 | critical | **Numeric roles reconstructed from strings.** `QuantityState` is rebuilt from the Token nodes' words as strings and re-split into sentences by the lexicon, ignoring the graph's Sentence nodes (`frame_state.rs`). The subject is the first content word that is not a number, the unit is the first word after the number, and the question entity follows a cue. The flags `SubjectIsEntity`, `SameSubject` and `UnitIsQuestionUnit` compare strings (`quantity/scorer/document.rs`) (N4) | every numeric derivation score | read the mention, Sentence and Entity nodes and their edges; subject-is-entity becomes a path test | role reversal and namesakes with the words held fixed (ROLE-ADDRESS-001) | no / no / no |
| LI-4 | high | **Pooled operand context.** The scorer's dense term is `W[op, slot] · mean(word vectors of the operand's sentence)`, cached per sentence in `quantity/scorer/mod.rs`. Operands in one sentence share this term even under role reversal | the numeric read's derivation scores | a graph-address read over path types (relation, direction, scope, version) | ROLE-ADDRESS-001 primary rule | no / no / no |
| LI-5 | high | **Gate keyed by words.** Production uses the default `gate_key`, the last two words plus the question words (`compose/numeric.rs`), read by the value and Boolean offers. The opt-in address table keys on counts and word classes (`R`, `Q`, `P`, `K`, `c1`, `c2`) | the default key: every numeric checkpoint without an address table, B2Y included | gate features from addressed role paths | with the same words, removing only the role edge closes the gate; controls unchanged | no / no / no |
| LI-6 | high | **Comparison re-derives the slot class.** It drops the class already on the `slot/<class>` edge and re-derives the value's kind by embedding cosine (`compare.rs`) (N3) | the Boolean read | compare on the stored class, for every candidate entity | re-class one edge with the words and embedding fixed: only that entity's status moves | no / no / no |
| LI-7 | high | **Continuations keyed by context words.** Slot continuation counts are keyed by context words, not by the node that was read (`slots/read.rs`) (N5) | the slot read's post continuation | key the counts on the addressed node's type and relation | two namesakes in the same context continue according to the node read | no / no / no |
| LI-9 | critical | #235 versions identity writes and checks pins on ordered operands before Result reuse. A resolved Result can still lose the mention selecting it between frame_state.rs and offer.rs. | slot and quantity uses, future holders | engine convergence must preserve the use-site revision separately from shared arithmetic | repoint one mention, invalidate only that use, retain independent uses and replay the old revision exactly, including holder paths | partial / partial / partial |
| LI-10 | high | **One run per form.** The reuse read's copy run keeps, for each candidate form, only its longest run over the form's earlier occurrences (ties to the later occurrence), even though the graph retains one span per Token before that reduction. The winning occurrence is still chosen at read time. Two occurrences of one form can continue different copies. | the reuse read's `copy_run`, `run_crosses_end` and gate `longest_run`, only in a policy that declares them | a run per witness, read as a distribution over witnesses | two occurrences of one word continue copies of different lengths; detaching the longer one's form moves the run to the other's, and its prediction with it, other words unchanged | yes / no / no |
| LI-8 | high | **Clock separated from weight** in dbd625a9. `slots/versions.rs` writes REVISION and unit-weight edges | the slot walk reads the revision clock | verify independent edits | change confidence without shifting recency, then recency without shifting confidence | yes / yes / no |
| LI-11 | high | **No selected member reference.** The weighted path used to sum converging routes. Require a traced diamond, redundant route deletion and conflicting weight refusal before accepting the replacement. The unique-source projection retains one score per admitted word. It suppresses equal words across sources at any positive rival weight. The graph and borrowed support view retain the source and Token endpoints, but no downstream operation receives a selected Token pinned to its dependencies. | Clause fit and selected read when enabled | Engine owns occurrence-level selection and dependency tracking under shared admission | With unchanged words, swap membership alone and show a subsequent computation uses the new Token. Include equal forms, irrelevant edits, independent restoration, invalidation and cold reconstruction without rerunning the lexical query. | no / no / no |
| LI-12 | high | **Same-word destinations share support pins.** In both 11c7180b and bbe3644c, two destinations in one assignment retain distinct SUPPORT_VALUE edges but receive the union of supporting versions for their word in compose/slot_step.rs. Excluding one destination removes its pin from that union. The proposed repair retains the aggregate only for retirement and resolved reads. Each marginal Support depends on the versions from paths ending at its own destination. Logged same-word controls check sibling eligibility in both directions. Independent consumer and cost review remain open. | Marginal slot settlement and downstream eligibility | Engine owns review of per-destination support while preserving the assignment marginal and each use. | Revise one destination alone with its sibling still eligible, then reverse the roles. Check the exact affected use, unchanged sibling support and consumption, independent peer, restoration and cold replay. | directed fixture / logged eligibility / open |
| LI-13 | high | **Repeated focus can assign incompatible candidates to one revision.** SlotRules supplies word keys. Each copy resolves to the latest matching mention before the Cartesian product. On supplied graphs at 12f372ef and 7d9dbbe2, 2 of 3 supports for two equal keys and 6 of 7 for three choose conflicting candidates for the same owner and revision. They remain eligible. | Slot focus, marginal probability and assignment admission | Engine owns occurrence-aware focus and consistent choices per revision. Relationships independently verifies. | Cross two different Tokens bearing one word with two uses of one revision and two distinct words with the same alternatives. Preserve multiplicity of uses. Require independent assignments only for distinct referents under the declared policy. Check skew, reversed allocation, admitted counts, directed edits and replay. | supplied graph / open / open |
| LI-14 | high | **A correction of a retired observation reported success and changed no binding.** Main skipped a waiting request whose version the budget had retired, and a repeated edit that changed nothing could retire another observation. Now a restated version makes room for itself, an unchanged edit that could only retire another observation is refused, and a correction of a retired observation is refused whole with its revision (`SlotWriteError::Retired`). | Deferred slot bindings after identity edits | Knotrail provides generic retention that asks which versions a live dependant still needs. | Four planted faults are caught. In 400 random sessions of 40 steps, QLM and an independent rule differed 34 times at 4 versions and now differ 0 times at 4, 8 and 16. Independent review remains open. | yes / yes / open |
| LI-15 | high | **A push could bind an entity to itself, and every later read of that slot failed.** After an edit made two words mean one entity, settling a pushed sentence stored the binding, and the chain reader refused it with `SelfBinding`. Now one rule in `plan_binding`, which every writer uses, refuses it. A pushed sentence keeps its request, records the refusal on it (`self_bindings`) and writes no binding, so an edit of either mention can still bind it at its own revision. A valid value said earlier in the same sentence is kept. **Open:** that sentence then has two requests for one holder mention, class and revision. Once an edit makes the refused one bindable both would bind at one revision and neither yields, so a correction of the subject's mention or of the refused value's mention is refused whole (`Revision` or `SelfBinding`). An edit that would give a stored binding its own holder as value is refused whole. | Slot bindings after an identity edit | The refusal is done in the engine. The engine owes the rule by which the later value supersedes the kept one. Owner ruling, 26 December: keep what was said, never store it as a binding. The rule is slot semantics, not a limit on reflexive relationships elsewhere. | `slot_identity_sets.rs` reproduces the fault, with replay and unrelated bindings as controls. Exit test for the open part: after 20 19 13 END on that fixture, moving the subject's mention to another Entity binds 13 there and 19 yields, moving it back restores 19, and replay is exact both times. | yes / yes / open |

### Occurrence and sequence audit

[Guardian findings on e400ffa7](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7876305402).
Engine convergence owns the following open losses unless another owner is named. F3, F1 with N-D, and N-A gate semantic
identity admission in native checkpoints. A statistical baseline can use word priors.
Its success cannot establish that later readers can still address individual occurrences.

| Finding | Current dependence | Closure test |
|---|---|---|
| F3 | #256 uses sequence edges for block membership, exact context, copy and evidence order. See the F3 consumer list above for remaining uses of allocation order. | Permute every node including Tokens and compare predictions and provenance, then change a relevant link. Detached relabelling in #257 preserves token order. |
| F1 / N-D | Partly closed in the graph. Every Token of a composed session whose word is known links to one form node, one per word whether or not the vocabulary has it, by one writer that a word edit, undo and replay also use (`lexical.rs`). A form is no referent: two people of one name stay two mentions. Still open: the copy read alone compares forms ([`copy_read`](../../crates/qlm-block/src/copy_read/mod.rs), version 2: a word without a form matches nothing and is reported). The evidence read counts a word's uses by id. The base readers read the shared unknown row for every absent word. That row is a statistical prior, never an identity. No form can yet be predicted. The surface is lost before the push in the cases of DB-47. `sentences/1` splits a name such as Zoë into two Tokens (`zo`, `ë`), so it has two forms and no single one. Copy excludes unknown successors. `fit/corpus.rs` drops unseen forms during encoding. | Preserve two distinct unseen names and a repeated occurrence through preparation, graph writes, addressing, copy, reload and correction. Keep in-vocabulary controls exact. |
| F1 / N-D temporary exception (rule 9, #266) | Tokenisation owns the [source probe](source-occurrences.md). `SourceText` and `qlm source-check` use a standalone Document and leave closed native input unchanged. | Before attachment, give characters a separate typed field, never a scalar in the word ID, and enforce a caller work limit and cancellation. Replace closed input in acquisition and inference using the ordinary session’s single Document. Round-trip all five SVAMP `+` prompts exactly and keep two unseen names and their repeated occurrences independently addressable through copy, edit, replay and reload. If unattached by native-0b, delete `SourceText` and `source-check`. |
| E3 generic version removal (#268) | Engine convergence owns generic `RemoveEdges` clearing `value_of`, `version_of`, `state_of` and `derived_from` pins. The shared planner now refuses these clears. Slot retirement releases its value with the recorded reason. Verify [atomic refusal](../../crates/qlm-block/tests/graph_writes.rs) and [preserved pins](../../crates/qlm-block/src/cycle/identity_tests.rs) on main. A6 still covers writers outside this planner. | Refuse generic removal outside the owning version or dependency writer, including mixed lists, with no partial changes. Verify legitimate slot version replacement and retirement, preserved historical pins, eligibility and exact replay. |
| E4 non-finite lift scores (#268) | Engine convergence owns scores entering through `Graph::add` and ranking in `address_rows`. Direct token write validation covers only one entry point. | Inject NaN and both infinities through lift and address paths. Require typed refusal, intact indexes and no panic. Distinguish refusal from a valid empty address. |
| E2 API refusals (#269) | Engine API owns the remaining blanket `From<String> for Refusal` conversion. It hides distinctions among internal engine faults at a public boundary. | Remove the blanket conversion. Propagate typed load, graph, admission and generation causes to Rust callers, preserve distinct codes in RPC and HTTP and verify CLI error records against the frozen gate. |
| E2 source refusals (#266) | Tokenisation owns `SourceError::Append(String)`, which loses the underlying refusal type at the Document boundary. | Before attachment, propagate typed refusals through the public API. Test exhausted work and cancellation for exact variants and no partial writes. |
| N-A | `slots::project` now takes the strongest node marginal per word. Settlement reads all witnesses before word projection. | `projection_tests` swaps same-word value IDs under unequal support and checks distribution bits. Partial evidence only. Engine convergence must compare max against summing distinct referent marginals on held-out fitted namesakes with fixed relationships, then reverse one binding and check direction, each surviving witness and bit-identical relabelling. Max preserves the prior non-additive policy. The test establishes order independence only. |
| F2 | `evidence_read/history.rs` and sentence candidates infer distance from END values. | Move membership at fixed words and verify distance follows the sentence relations. |
| LI-9 unresolved uses | Numeric offers pin resolved substitutions only. A mention with no identity or with no eligible candidate supplies its observed value. Later resolution can change the operand while leaving the old Goal eligible. Engine convergence owns this and the remaining downstream support through expression and reuse. | Resolve each case after expiry. The old dependent Goal and its downstream uses must become ineligible, with history readable and a second offer through an independent mention unchanged. |
| Numeric write refusals | Engine convergence owns the loss of WriteRefusal type at the String boundary of compose/numeric.rs offer_in_region. | Exhaust dependency room and check the exact refusal variant at the public read boundary with no partial writes. |
| F4 | `evidence_read/compute.rs` deduplicates recency by spelling. | Keep namesakes independently addressable through the reduction and trace each contributor. |
| F5 / M10 | Story counts and `readout/rows.rs` terms are lexical priors. Story candidates still depend on a derived word cache with debug checks. | Rebuild from the graph. Separate namesakes in the addressed read even when their lexical prior agrees. |
| N-B | Counted binding in `invoke/step.rs` and `cycle/invoke.rs` uses quantity rank and one result class. Exhaustive binding is a separate path. | Preserve binding under allocation permutation and distinguish results by derivation. Reversing a holder edge must move the matching operand. |
| [#265](https://github.com/chrishayuk/qlm/pull/265) endpoint policy | Engine convergence owns the [bounded research read](occurrence-acquisition.md). Divide each rule's odds across distinct target occurrences, then keep the maximum per target in one observed history. [Sealed 004-D reproduction](https://github.com/chrishayuk/qlm/pull/265) tests fidelity only. | Compare maximum, sum and noisy-or on held-out documents with identical acquisition inputs, grammar, search limits and coding. Record signed bits, coverage, reversals, shams, witnesses and cost. Do not generalise this policy before that comparison. |
| #265 lexical equality | Sources, activation and veto match symbols at concrete positions. Two namesakes can trigger the same rule. Prefix vocabulary binding and the v1 limit of 64 Tokens constrain the scope. | Engine convergence must address identity through relations, swap just one namesake binding, verify selective activation and veto, relabel, replay and undo. Compare matched lag and gapped controls. |
| #265 rule 9 exception | Engine convergence owns the bounded occurrence read. Acquisition and execution now accept an ordinary exact mixture and changing base. The empirical F0 prior is a supplied research configuration. Dense copy and occurrence paths share the final copy proposal. Their address and gate policies differ. | Before native-0b inclusion, require independent cold parity, a held-out benefit over dense successor copy, and one lexical source in the ordinary session. Remove redundant addressing if the comparison establishes equivalence. Remove the isolated prior configuration from the candidate if it lacks a production use and retain its sealed research record. |

### Correlated identity assignments (open, separate from N-A)

Engine convergence owns this investigation. In `slots/support.rs`, `read_scope` forms the
Cartesian product across focus mentions and multiplies shares. This is valid for independent
choices. The graph currently supplies no joint compatibility test here. A common spelling
or endpoint alone cannot establish that two choices share an interpretation.

For example, two equally weighted branches licensing only (A, red) and (B, blue)
have the same per-mention marginals as four independent pairs. The product assigns
one quarter each to (A, blue) and (B, red), giving incompatible pairs half the mass.
This is a counterexample to the independence assumption under shared choices. Its
reach on ordinary documents remains unmeasured.

For the exit test, hold words, weights and marginals fixed. Change only shared branch evidence.
Require zero mass on incompatible pairs, total mass one, both legal witnesses with their
revision dependencies, selective invalidation and exact undo. The independent control
must retain all four pairs. Refuse incomplete enumeration. Word projection in #260
happens downstream and leaves this question open.

**Authority fallback** (the graph silently stops being authoritative):

| id | priority | mechanism | production use | replacement | closure evidence required | built / active / causal |
|---|---|---|---|---|---|---|
| F-1 | critical | A closed segment falls back to `Source::Text` when the mark offset exceeds 62 or `room_for` fails. Open segments use text separately (`frame_state.rs`, N8) | closed segments at those limits and open segments | refuse with a type, or write provisional mentions in a region; never a silent fallback | test offsets 62/63 and capacity at and below the bound. Require editable mentions or a typed refusal | no / no / no |

**L-history** (still in a log or replay, but not addressable by later computation):

| id | mechanism | replacement | built / active / causal |
|---|---|---|---|
| LH-1 | legacy slot replacement loses the old occurrence | #210 opts ordinary writes into bounded history. Require dependency-aware retirement and distinct absent and retired intervals | partly / opt-in / no |
| LH-2 | copy settles only the best place | keep every matching source and successor pair through observation | no / no / no |
| LH-3 | spelling's alternative attribution discarded with its scratch region | retain source witnesses across EOW | no / no / no |
| LH-4 | the graph walk keeps only the winner after an update; production `offers()` scores with `Combine::Max` | witnesses retained, not only read (`Walk::paths` is called only by `SlotView::paths_from`, which only tests call) | partly / no / no |
| LH-5 | value and Boolean selection pass only output ids and weights to settlement | keep Result, ordered operands and comparison pair | no / no / no |
| LH-6 | in-word and after-answer: completing the word closes access to unresolved witnesses | carry explanations through the sign, EOW and END | no / no / no |
| LH-7 | numeric explanations survive observation, while a resolved Result can lose its selecting mention before reuse | [test observation, reuse and learned reversal separately](guardian.md#deferred-commitment-across-steps) | partly / partly / open |
| LH-8 | the cycle keeps only the first template's alternative parents | keep independent parent assignments | no / no / no |
| LH-9 | distribution scheduling: settlement receives no action ids | one eligible action set and a distinct observation step | no / no / no |
| LH-10 | `run_cycle_scoped` releases non-kept chains, including rejected evidence. Reached only from the Python API (`qlm-python/src/cycle.rs`); composed sessions use `run_cycle` | retention with recorded retirement reasons (§2.8) | no / no / no |
| LH-11 | edits and reconstruction: an alternative becomes available again only through replay | reweight live state without replay | no / no / no |

**Newly discovered losses.** Record each one here with its date, its finder and the code reference, and count it
separately so that honest auditing is rewarded.

| id | found | where it went | checked |
|---|---|---|---|
| N1 | 18 Dec, code review | merged into LI-1 (reads choose the first namesake) | verified |
| N2 | 18 Dec, code review | **under investigation.** Slot values are word-keyed Entity nodes, so Tom's "red" and Lily's "red" are one node. Edits re-point edges from the owner, so neither owner's edit reaches the other. A value as a type may be defensible; the question is whether a value *occurrence* needs its own identity (where and when it was stated), which today lives only in the edge's weight-as-time (LI-8) | reviewer |
| N3 | 18 Dec, code review | new entry LI-6 | reviewer |
| N4 | 18 Dec, code review | merged into LI-3 | verified |
| N5 | 18 Dec, code review | new entry LI-7 | reviewer |
| N6 | 18 Dec, code review | **withdrawn.** `project()` deduplicates slot offers by word for the prediction, but since #203 settlement writes one `slots.read` edge per supporting entity, so later computation keeps the distinction (aggregation, not loss) | verified |
| N7 | 18 Dec, code review | new: LI-2 now records the disconnection | verified |
| N8 | 18 Dec, code review | new entry F-1 | verified |
| N9 | 18 Dec, code review | new entry LI-8 | reviewer |

**Direct relationship use (source check at cdd8a4f).** Block, story, exact, evidence, copy and
readout consume Token rows and ids. This observation cannot rule out indirect effects through those rows. Composed budgets do allow edges (`document_budgets` and the
composition's additions); only the standalone token graph has none. Spelling follows its own `spell.next` symbol
chain, which is bookkeeping. The numeric read follows its mention and Result bookkeeping edges (`numeric.mentions`,
`identity`, `candidate`, `derived_from`). Only the slot and Boolean reads consume a relationship between entities
(`slot/<class>`).

**Every DEL4 candidate** reports, for each entry above, its level (built, active or causal), with code references
and, for "causal", the matched-intervention result and its four hashes. A candidate that only adds infrastructure
moves no entry past "built".

### Two DEL4 scorecards

Both scorecards matter. The first is about the engine; the second is about whether the model uses the graph.

| engineering convergence | state | model convergence | state |
|---|---|---|---|
| shared graph | partly (condition 1) | stable semantic identity | no: LI-1 |
| shared execution | partly (condition 2) | relationship-sensitive predictions | partly: supplied slot and number-mention edits move predictions (`tests/cases/`; DEL4 edit pairs). No prediction yet changes because of relationships constructed from text (LI-2, LI-3) |
| shared addressing and selection | no (condition 3) | learned graph navigation | no: walk weights are edge time or supplied. The learned reads address token nodes only |
| no independent semantic stores | no (condition 4) | learned computational allocation | no: fixed step order, beam of one |
| traceable and causally editable predictions | partly (condition 5) | preserved computational provenance | partly: `derived_from` and Result trees exist. LH-5, LH-7 and LH-10 remain |
| acquisition through selection and execution | partly (condition 6) | learned capability selection | no: MEAN2 natural selection 0/20; unknown names refused (`MissingSymbol`) |

The first model-convergence experiment is ROLE-ADDRESS-001 (qlm-archive `experiments/ROLE-ADDRESS-001/PROPOSAL.md`,
a draft for delivery and E3): "Tom gave Lily three apples" against "Lily gave Tom three apples", with the same
vocabulary, quantities and parameters, and the prediction and its trace following the relationship.

## Fixed: expression was tied to commitment (#128)

Found on main dd57017 after DEL3-B2 was frozen (delivery, confirmed by the engine, 13 December 2026); fixed by #128.
A said number's `expresses` edges reached only the committed Results that produced it (a filter on `status/committed`
in `compose/numeric_step/settle.rs`). They now reach every Result on the graph that produced the value, as
`quantity::graph`'s module docs state: expression never decides commitment, and saying changes no status. Answers and
probabilities did not change (zero differences on the self-contained gate). On 300 SVAMP requests, 235 of 298 answer
sayings gained edges to uncommitted Results (43 that expressed nothing before, 192 that now also link the other
derivations of the same value). **DEL3-B2, frozen on dd57017, still carries the old behaviour.**

## Next milestones (owner's decisions, 12 December 2026; state on 13 December, history)

1. **Engine consolidation: done.** Read introspection, admission, checkpoint hardening, random-sequence session tests and one-state
   decoding are merged. Qualified together: 39 of 39 correctness checks, 17 of 17 timing and determinism checks
   ([baseline](../benchmarks/ENGINE-BASELINE.md)).
2. **A self-contained checkpoint: done** (13 December; the transitional reference checkpoint passed its acceptance gate). The engine loads and runs a language and computation model with no research Python and no
   fitted files outside the checkpoint:
   - the numeric read's scorer in Rust, with its word lists and feature templates as checkpoint data (section `read_templates`);
   - replacing chosen sections of a checkpoint with every other array unchanged (`write_sections(replace=True)`);
   - a changed model has its own identity, and a session's `record()` names its model, admission policy, composition and read policy,
     or says that one is untracked because the caller gave it;
   - native sampling (temperature, top-k) from given random draws;
   - `qlm run`: a whole composed model answering requests from its checkpoint alone.

   The first such checkpoint is a reference for the execution contract, not a clean model.
3. **Trustworthy acquired computation: in part.** Execution contracts (#110 to #114) are checked where a composition's numeric read
   applies a checkpoint's capabilities, nested calls included, with refusal causes told apart. Not yet: the cycle and `invoke`
   paths, acquired-only execution with no fallback to supplied operations, and conformance part B
   ([capabilities.md](capabilities.md#validated-domains-built-in-part)).
4. **One computational cycle: the composed stages are done** (#121 to #126, each with parity; DEL3-B2 is frozen on dd57017). Next,
   the base story session's state onto the graph; then collection state as ordinary
   graph state, with general insert and remove effects (contract reviewed first) and acquired role binding. There will be no permanent
   inference path for collections alone. Supplied role rules are allowed only as marked checkpoint data, to test parity.

Limits and cancellation for long sessions, scoring and extraction continue through all of them. `Combination` (#102, a general dense
transformation) is held until research that needs it is qualified. Every requirement and its state: q-lm `docs/architecture/engine-requirements.md`.

## Convergence progress

| step | what | state |
|---|---|---|
| W1.1 | shared identity (wgraph ↔ alu `NodeId`, `ModelRef`) | done (Python parity identical) |
| W1.2 | typed working-graph state (kinds, exact attributes, edges, provenance, budgets) | done |
| W1.3 | the `Address` contract: Lift, Same, HasValue, Follow, Back; shared normalisation | done |
| W1.4 | the CLI refuses composition sections it cannot run | done (PR #67, merged) |
| W2.1–2.2 | quantities, goal, Result nodes on the graph; derivations by `Transform::{Alu, Capability}` | done (nr7-em native parity identical) |
| W2.2b | **derivations consume the graph**: `derive_on_graph` reads every operand from node attributes and writes each result before the next level reads it; the composed session's numeric read derives on its question's working graph and reads the value distribution back from the goal's `candidate` edges | done (the only derivation path since 2026-12-13, when the in-memory enumeration it was exactly equal to was removed; nr7-em native parity) |
| W2.3 | capability libraries in the canonical store: `qlm_synth::import::library_from_export` (MID-CURRICULUM-001: 42 capabilities; 1,320 calls identical from store and export, 1,279 of them values) | done |
| W2.4 | capability addressing and execution over the graph: `qlm_block::invoke` (any address scorer → arity/domain/definedness filter → counted binding → exact execution → Result node with provenance; re-address consumes the written result) | done (engine); research result below |
| G3 | research gate: graph-state capability addressing against the lexical and static controls, on 356 fresh items | **FAIL** (graph 0.289 vs lexical 0.278, static 0.247, shuffled 0.104; compositions 0/90 exact chains): H1 stops in this form; consolidation continues |
| W3.1 | slots on the working graph (Entity nodes, `slot/<class>` edges; private BTreeMap removed) | done (numpy parity 1e-12; compose parity) |
| W3.2 | one shared `Document` per composed session (token stream, seen set, word stream, working graph); stages read it | done (two private token histories removed) |
| W3.3 | weighted selection: `qlm_block::select` (one counted estimator for every gate) | done for the estimators; the mixtures were already one (`mix::linear`, `mix::log_linear`) |
| W3.4 | text layer `sentences/1` in Rust (`spell::TextLayer`); Python and CLI delegate to it | done (188,401 comparisons, 0 mismatches against package and research references) |
| W3.5 | Python wraps the engine: `qlm` stable API; `qlm.graph`, `qlm.capabilities`, `qlm.learn`, `qlm.block`, `qlm.observe`, `qlm.transitional` | done (layout test: every engine name in exactly one module) |
| W3.6 | scoped regions in the working graph (`qlm_wgraph::region`: lifetime, isolation, closure commit with remap, discard, budgets; Python `open_region` / `commit_region` / `discard_region`); the numeric read runs in a region of the document graph and keeps only its selected result | done (10 region contract tests; compose and nr7-em parity unchanged) |
| W3.7 | statistical features on typed nodes (`Graph::set_features`, `address_typed`, `LiftTyped`; Python `set_features`, `LiftTyped`): one lift scoring routine for tokens and typed nodes, a separate typed index, regions release and re-index them | done (mechanism; token prediction unchanged, tested). Which features results carry is a research decision (G3 follow-up) |
| W3.8 | engine requirement 6, dense node features: storage beside the sparse features (`Graph::declare_dense` / `set_dense`, contiguous rows per type, `max_dense_values` budget, regions release and remap rows), addressing (`DenseBilinear` under `Address`), the weighted read (`read_dense`) and transformation with write-back (`Matrix::apply`, `set_dense_transformed`); Python bindings | done (synthetic parity to 1e-12; token prediction unchanged, tested). Learning the maps is out of scope |
| E1 | effects step 1: `qlm_program::effect` (Keep / Unknown / Set(program), queries; content id over capability ids; JSON) and `qlm_block::effects::apply` (one pre-event snapshot, Event node with `role:<i>` edges, versioned state nodes via `version_of`, Result node for queries, region commit or discard; absent / unknown / value reads; caller budgets incl. versions per entity) ([effects.md](effects.md)) | done: MID-SEM-001 `apply_effect` parity 440/440 (11 effects; 194 updates, 55 answers, 191 undefined); acquisition is E2 |
| E2 | effects step 2: `qlm_synth::effect` acquisition (per role Keep / Unknown / linear term in the documented `effect::order` policy, latent orientation per example, smallest consistent combination by total size then index, checked by executing through `Effect::evaluate_on`; caller budgets, cancellation; JSON via `run_request` with `effect`) ([effects.md](effects.md)) | done: MID-SEM-001 `acquire_effect` parity 11/11 effects, 550/550 orientations, counts, ids equal step 1's; role binding and writing states from sentences (step 3) are target |
| E1–E2 py | effects in Python (`qlm.capabilities`: `Effect`, `observe`, `current_state` → `EntityState`, `versions`, `apply_effect`, `acquire_effect`, `EffectRefusal`); the capability JSON gains node op `COPY` (a bare-input term's register copy, which had no JSON form) | done: `test_effects.py` reproduces both parity fixtures through Python (440/440 apply cases; 11/11 acquisitions, 550 orientations, counts, ids), refusal atomicity, absent / unknown / value |
| R9 | engine requirement 9, per-step execution records: `qlm_program::exec::call_traced` (the same machine as `call`, its `StepRecord`s kept within a caller `trace_bits`; refused step ends the trace as `TraceFull`); Python `trace_call(entry, ...)` / `Library.trace(id, ...)`: per step index, instruction, reads, writes, error, registers after it (opt-in snapshots), plus the engine's `replay` of the records | done: results equal the untraced call's; replay reproduces the final store; deterministic. **Not recorded:** a nested call's inner steps (the caller's trace holds one literal `WRITE` per result; their steps count in `work_used`) |
| R10 | engine requirement 10, tracing programs that read memory: `call_traced(op, args, alu, bits, trace_bits, caller, work)` takes the same caller memory as `call` (`Option<&Store>`); `exec::caller_memory(cells, window, bits)` builds one for a top-level call (cells at addresses `0..`, an optional window, bounded by `bits`; refusals `Memory(..)`, `WindowOutsideMemory`). Python `memory=[ints]`, `window=(base, stride, len)` on `trace_call`, `Library.trace`, `call_operation`, `Library.call`; a memory read is in `reads` as `("[i]", value)` (registers `"r<i>"`), memory and window returned once at the top level | done: all 9 memory-reading curriculum operations traced; results equal the untraced call on the same memory; replay from `initial` (registers plus the viewed memory) reproduces the final store; without memory still `NoMemory`. The memory is read-only (never written, so not in snapshots) |
| R11a/R11b | engine requirements 11a/11b, invoke bindings: operand reuse (`InvokeConfig.bindings = Bindings::WithRepetition`, every k-tuple in lexicographic order, bounded by `max_bindings`, refused beyond; `Distinct` is the previous behaviour) and caller-declared constant operands (`invoke::write_constant`, a Quantity node marked `constant`, provenance Supplied; offered by `operands` as `kind:constant`, `constant:<value>`); Python `invoke_step(..., bindings=)`, `write_constant` (formerly `add_constant`, kept as a deprecated alias), `is_constant` | done: `square = multiply(x, x)`, `double = add(x, x)`, `successor = add(x, 1)` in Rust and Python; distinct-mode outputs unchanged; region refusal atomic |
| C1 | review compromise 1, **capabilities in the model** (review-2026-12-08): (a) the canonical library serialisation moved into `qlm_program::capability::json` (`qlm-synth` re-exports it; one implementation); (b) checkpoint section `capabilities/1` (the store form, every content id verified on load, `qlm_block::ModelLibrary`); (c) `numeric_read` names capability ids (`read.capabilities`), resolved against the section, refused when unknown or without a library; (d) Capability nodes written when a composed session opens, `ModelRef` resolvable (`ModelLibrary::resolve`); (e) **addressing over Capability nodes** (`qlm_block::capability_address`): candidates resolved from the nodes, a counted class-A table P(capability | state features) fitted from the cycle's Accepted chains, an `Address` (`CapabilityNodes`) and the cycle's/`invoke_step`'s scorer, Python `fit_capability_address` and `run_cycle(invoke={"address": table})`; Python `qlm.load(path).capabilities`, `qlm.write_sections(..., capabilities=)` | **done except for three items**: (a)–(e) done. (f) The fitted capability address is a checkpoint section, `capability-address/1` (content id verified on load; it requires `capabilities/1`; Python `model.capability_address`, `write_sections(..., capability_address=)`). (g) Promotion provenance (composed from, template id, constants id, verification record) is persisted as an optional map in `capabilities/1`, outside the content ids. Existing checkpoints load unchanged. **Open:** an invoke stage that names capability ids; the capability address in the numeric read; `ComposeConfig::from_json` (Python's composition builder) cannot name ids (only a checkpoint's sections can) |
| R11c | engine requirement 11c, the bounded cycle driver (review compromise 2): `qlm_block::cycle` (`Transform` with Invoke, Effect and Dense kinds; `run_cycle` owning beam, per-kind expansion and work budgets, cancellation, a region per step, order-free content-addressed templates, dedup by template id only, deterministic ties, independent branches bounded by `max_branches` with connected acceptance, bounded rejected storage with records, `GoalTest` with a stopping log-probability, `TypeGoal` baseline and `ScoredGoal`); `effects::apply_versions_counted` (an effect at a derivation's own state version, number optional); Python `run_cycle`, `DenseMap` ([cycle.md](cycle.md)) | done for the cycle mechanism: triangular = quotient(multiply(n, add(n, 1)), 2) composed from the curriculum library in Rust and Python; existing `invoke_step` and effects tests unchanged. The composed session's steps and the numeric read's derivations now run on the cycle (W5, T1.2c); R12 done (below) |
| R12 | engine requirement 12, promotion of a cycle template into an acquired capability: `qlm_synth::compose::from_template` (an invoke-only `qlm_program::template::Template` plus constants compiled by the term stage's own lowering into ONE program with a `Call` node per step by content id, steps in canonical order; refused, named: Effect / Dense steps, bad refs, dead steps, unknown ids, arity, multi-result or memory capabilities; verified by `exec::call` on the caller's cases under per-call work, store bits and a `Meter`, recorded as a FUNCTIONAL TEST; admitted to the `Library` with provenance Acquired, composed from the step ids and the template id, kept beside the store; an identical program not duplicated); JSON `run_request` with `promote`; Python `promote_template`, `Library.entry` / `Library.provenance`. The template vocabulary moved to `qlm_program::template` (re-exported by `qlm_block::cycle`, ids unchanged) | done: triangular = quotient(multiply(n, add(n, 1)), 2) from the cycle promoted, n(n+1)/2 on fresh inputs, stable id, the same id for one template in either step order; a later cycle reaches triangular in ONE invoke step (Rust and Python); refusals leave the library unchanged. **Not built:** a formal or exhaustive verification mode (formal proofs stay research-layer Lean) |
| C3 | review compromise 3, **token prediction over graph nodes** (review-2026-12-08): sessions write each token as a Token node (token index, `block.position`, dense rows `block.address` and `block.value`, plus `block.embed` and `block.value.head{i}` where the model reads them) and each sentence as a Sentence node carrying START's rows (`qlm_block::token_graph::TokenGraph`, caller budget `max_tokens`, `budgets`/`row_width`, atomic refusal, never inside an open region); the block's bilinear attention is an `Address` over them (`BlockAttention`; band from the token-index distance; same arithmetic as `Addressing::scores`/`score`), for the primary route (`Model::route_on_graph`) and further heads (`Model::head_route_on_graph`); **the reads are graph-addressed**: the primary read, a first-pass state's embedding read and the further heads' reads are `Graph::read_dense` over the route's nodes and weights (`token_graph/read.rs`); **one graph per document**: a composed session's base story writes its Token and Sentence nodes into the document graph (`StorySession::on_graph`, default of `Composition::session`; `Composition::session_on_path` chooses), whose budgets add the token graph's, and the document reads its token stream from the Token nodes (`Document::tokens`/`last_tokens`, the exact stage's context); bounded graph reads with a test-only array reference | **done for the session's addressing and reads**: scores, routes, reads, readout inputs, logits, story log-probabilities and composed-session log-probabilities bit-identical on both paths (synthetic: legacy, softmax/top-k/uniform/unit-sum with self, START and windows, `qb`, F3, role blocks, value table, further head, contextual value, story read, interaction block, story memory, sparse tables, matched policy; a composed stack with exact memory, mask term, slots, open vocabulary and numeric read in its regions; published bc and fr, including a composed session), greedy generation identical for 200 steps (`tests/token_graph.rs`, `tests/graph_reads.rs`, `tests/compose_sections.rs`, `python/tests/test_token_graph.py`). Cost (shared machine, noisy; array vs graph): long_context step (F3, top-4 read) 128 nodes 569 vs 550 µs, 1,024: 602 vs 588, 10,240: 690 vs 667, 102,400: 2.64 vs 2.74 ms; a softmax read over every stored node 128: 315 vs 381 µs / 440 vs 421 (two runs), 1,024: 462 vs 411 / 412 vs 450, 10,240: 1.25 vs 1.38 ms / 1.30 vs 1.38; composed session, 200 scored pushes: 97.1 vs 95.5 ms. All incremental sessions now require a bounded graph. **Open:** route slots still name sentence positions (mapped back to nodes); the story context and order index still require dependency checks. Full-sentence execution and fitting read token arrays |
| R13 | engine requirement 13, the readout input per position: `Session::next_state()` and `StorySession::readout_input()` (Python `StorySession.readout_input()`) return the vector the readout multiplies (the state row with the story read added and the interaction block applied), cached beside the next logits at no extra cost per step, so research computes sentence states and generation through one implementation | done: `readout.logits(readout_input())` equals `base_logits()` bit for bit (with and without story memory), reading it leaves every score unchanged; `test_story_read.py` checks it against the frame's readout input (< 1e-10, with story read, interaction block and the distance-aware read) |
| R16 | engine requirement 16, per-read introspection (`qlm_block::read_parts`): the one per-position code path records, when asked, each read's route, retrieved values and contribution (primary, its contextual value, each further head and its contextual value, the story read), the state with empty read columns and the state before the interaction block. `story_features` streams them for whole stories with nothing decoded (Python `BlockModel.story_features`: bounded batches, stories taken lazily, caller threads); `Session::inspect` / `StorySession::inspect` (Python `StorySession.inspect`) add every eligible candidate with its score and working-graph node | done: recording changes no state bit (both read paths); each contribution equals its session ablation to 1e-12; on dv3c, `x` and the four reads equal MR-003's 25,919 checked rows in every float32 bit, at about 1/300 of the CPU time of its six sessions (one 123-token story). A candidate's provenance is `None` unless its token was pushed with an origin (R14) |
| R14 | engine requirement 14, admission: `qlm_wgraph::Admission` is a reader's candidate policy over provenance modes (all, or the most recent n, per mode; a mode without a rule is not admitted), applied before scoring. A story session under a `StoryAdmission` (Python `story_session(admission=...)`, `push(tok, origin)`) gives its story read and its story memory their own policies over completed sentences: window, distances, counts, triggers, the previous-sentence term and the opening test are all over the admitted ones. Origins are recorded as the provenance of Token and Sentence nodes | done for story sessions: equals the two rebuilt sessions it replaces bit for bit (six policies, both read paths; on dv3c, all four arms of the delivery fixture exact); no policy, no change. The composed session passes the policy and the origins to its base model (`ComposedStack.session(admission=...)`). **Open:** its own stages (exact memory, entity mask, slots, spelling, numeric read) read the whole document and take no policy; reliability weights |
| REV | the final integration review of the convergence tree (two independent reviewers; every confirmed defect fixed with a regression test): the cycle's `max_work` charges proposing and refused work and caps each run at the work left (`work_by_kind ≤ max_work` always); a rejected effect version is never current state; `run_cycle_scoped` keeps only the chosen derivations, and `Chain` reports Event ids; entity state versions are not operands or address features; a commit the graph refuses gives `Status::Full` (never a silently dropped Accept); a Continue at `max_steps` is stored like a Reject; the evidence bound counts every kept node; a goal-test error stops the cycle; `ScoredGoal` validated; composed pushes atomic when the base refuses; `Document::push` checks node counts; one-step wrapper templates refused; goal features through an allow-list; `CapabilityAddress` requires its `"id"` | done (#93): correctness 38/38, 786 Rust tests; performance within 3% of the previous main except one bimodal microbenchmark, waived with evidence |
| H1 | checkpoint hardening (#100): a broken checkpoint is a named error instead of a panic or a different model; safe writes ([SECTIONS.md](../SECTIONS.md#what-the-container-refuses)) | done: none of the 84 checkpoints on the development machine breaks the rules |
| H2 | a composed push that fails after it has changed something ends the session (#101); random sequences of pushes, refusals, reads, regions and resets equal a clean run (#103, `tests/session_sequences.rs`) | done; **superseded 17 Dec**: a failed request now rolls back to the committed transitions (`compose/session/log.rs`); only a panic or a failed replay ends the session |
| O1 | one state times the readout without repacking the weights (#99, `readout/linear/row.rs`), bit-identical to the matrix library on aarch64, which stays in use for batches and other processors | done: permanent bit test; generation 2.5 to 2.75 times faster |
| W5 | the composed session's prediction as one ordered list of distribution steps on the cycle (#119 to #126): the evidence read and copy read (new), then exact memory, mask evidence, the slot read, spelling and the computation reads (migrated); the stage traits and the placement count are gone; the `seen` index is read from Token nodes | done: each PR gated with zero differences on the self-contained reference set and identical outputs on B2-pre and A5; delivery verified B1M and B2-pre |
| — | collection state; retiring the array read path to a test-only reference; which statistical features results carry (writing them in the derivations); step-local (span) addressing | target |

A negative G3 result stops only the semantic-addressing hypothesis it tests. Consolidation that preserves parity
continues ([principles.md](principles.md) §2).

## Mechanisms by element

| element | F / O | T (to migrate) | drift (to retire) |
|---|---|---|---|
| state | wgraph typed state and regions; one working graph per composed document, holding its Token and Sentence nodes; versioned entity state and Event nodes (effects); quantity graph writes; slots as Entity nodes and edges; the numeric read in a document-graph region | word-keyed Entities (one per word) and overwriting slot writes; the story's caches of the graph (checked by `check_indexes`) and the array path's token arrays; collection state (research layer); the numeric read's selector policy | B5.8 retirement proposed pending combined review |
| addressing | Lift, exact, relations; bilinear attention over Token nodes (`BlockAttention`, O); the counted capability address over Capability nodes (class A); story read (O); capability address scores (`invoke`); recency decay and successive-read weight, once each (`qlm_wgraph::decay`, re-exported by `select`); `Bilinear`, `Typed` and bounded `Walk` policies with path witnesses (`qlm_wgraph::policies`, #198, #202); `Preceding` for the exact memory's context | counted gate and address table, spell kernel (both spelling interfaces read weights through `Typed`), comparison cosine, both question-frame finders, mask evidence, evidence read (to wrap as `Address`) | – |
| transformation | ALU; capability transforms (`Transform::Capability`, `invoke::Invocable`); derivations on the graph; the bounded cycle over Invoke, Effect, Dense and distribution-valued transforms; the composed session's steps; H2x | – (the numeric read's own enumeration, beam and refusal counting were deleted by T1.2c, 17 Dec 2026: its derivations run on the one driver; see below) | – |
| capabilities | exec, canonical library and its JSON store form (`qlm_program::capability::json`), the checkpoint sections `capabilities/1` (with promotion provenance) and `capability-address/1`, Capability nodes, promotion of cycle templates and of acquired programs through one admission routine (`admit`, `from_program`, #196; functional test), acquisition provenance checked on load, import, acquisition, merging, modes | `qlm-synth::library` (splice reuse in search; not a store) | Python executors (reference copies only) |
| readout | linear readout; KN5 and exact memory (O); spell (O); `select` estimators | Slots, values and spelling use the composed cycle. The span-copy session was retired on 14 Dec 2026 | – |
| learning | counting, EM, convex fits, program search | one-frozen-component credit (attention, values, reads, story read, INT's own fit): transitional | **class C in the reference lineage**: the dv3 story read was fitted with credit through INT and the readout ([credit-audit.md](credit-audit.md)); INT's upstream option |

Retired from the addressing drift (2026-12-08, exact parity, every fixture unchanged):
- **Recency decays (3 → 1).** The slot read (`recency^age`), the span copy's match penalty (`-recency · age`
  before its softmax) and the spelling copy memory (`2^(-age / half)`) now all call `qlm_block::select::Decay`.
  They are one exponential decay in three parametrisations; each variant computes its stage's own expression, so
  results are bit-identical. Converting them to one parametrisation would move results by rounding: that is a
  re-fit decision, not a refactor.
- **ρ-weighted reads (2 → 1 weight).** The weight of successive read h, ρ^h, is `select::hop_weight` for both the
  span copy and the slot read. The two read loops stay separate: they differ in semantics (the span copy
  re-addresses spans by softmax from a salience-weighted query and sums the reads; the slot read follows a value's
  own slots once and combines by maximum, under the age decay).
- **Question-frame finders (2): not duplicates, kept.** `quantity::frame` (the value read's frame: after the last
  `label sep` pair, else a window; to the last question word, else the end) and `compose::QuestionSpan` (the gate
  keys' and Boolean read's latest question: the last mark, back to the last delimiter, else the start; none without
  a mark) are different functions of different references; a test shows they disagree on the same words. Both
  remain in the T column, to be wrapped as `Address`.
- The shared parameter check `select::finite_nonneg` replaces four copies (slot and span-copy `recency`, `rho`) and
  the slot read tables' private one.

## Remaining gaps (inventory of 2026-12-08, updated that night)

- **Parity-preserving moves.** An existing mechanism moves onto graph state or a common contract, with a fixture
  that covers it.
  - **Still to wrap as `Address`:**
    - counted gate (`counted_gate.rs`)
    - spell dot product (`spell/kernel.rs`; in the composed step its weight is stored as a row and read through `Typed`)
    - comparison cosine (`compare.rs`)
    - both question-frame finders
  - **Per-document memory still private to a stage:**
    - the composed session's list of value traces (a report, rebuilt from the graph when a value is said) and the
      numeric read's policy object (the selector); the read's offers, marks and posterior are on the graph
    - `StoryState` / `StorySession`: on the graph path these are caches rebuilt from Token nodes and checked whole
      (`check_indexes`, 16 Dec); the readout input is a per-position cache; only the test reference can hold a story without a graph
  - **Learned statistics fitted in research Python and only consumed by the engine:**
    - value-gate counts (`numread.build_stats`, consumed by `CountedGate`)
    - Boolean answer-table counts (`boolread.stats`, consumed by `AnswerTable`)
    - EM mixture weight `lam_em` (`state_em.py`)
    - operation-selector templates and weights (the native `TemplateScorer` implements `ReadPolicy` and consumes them; composed Python sessions require the native scorer)
- **Intentional changes.** A new mechanism or a research decision, each needing its own evaluation.
  - **Statistical addressing of computed results.** `set_features` / `LiftTyped` exist, but no stage writes features
    on Goal, Result or Quantity nodes. The Boolean read's status is not written to the graph. Choosing the features
    is the decision that comes before the G3 follow-up.
  - **Collection state.** The `Collection` node kind exists, but nothing in the engine creates it. The research
    version (`collread.py`) is private Python. Event state is done: effects write Event nodes and versioned entity
    state ([effects.md](effects.md)).
  - **Semantic effects: done.** Effects are a transform kind of the cycle (`qlm_block::effects`, `cycle` Effect
    kind), with acquisition in `qlm_synth::effect`. Binding roles and writing states from sentences is still target.
  - **Story-read learning.** The class-C fit is replaced by the clean dv3c lineage (credit-audit.md); it is a
    replacement, not a port.

## Unification-2 (17 Dec 2026): one lifecycle, one selection contract, one derivation driver

Merged as one branch (PR #193), each slice gated and reviewed; the owner's rule for all three is in
[principles.md](principles.md): unification does not mean uniformity (families differ only as declared policy data).

| slice | now ONE | retired | declared debt (each with its deletion condition in the code) |
|---|---|---|---|
| S2.1 step lifecycle | every operator's word-start lifecycle (`cycle::Operator`: read, room, advance); one write routine for every settlement (`cycle::apply_writes`) | `ComposedSession::numeric_push`, `NumericStep::settle`/`expire`, `Pending`, `StepOperator::has_read`/`make_read`, `expire_result`, `numeric_at` | some writes of a push are not on the write list (`ComposedSession::last_writes`) |
| S2.2 selection | every read's open test, mixture, commit and expiry (`cycle::selection`, [selection.md](selection.md)); one write list per push | 9 hand-written gate-open tests, copy read's private `mix`, `CountedGate::open` (Rust and Python), the Boolean pre-filter, per-settlement writes | per-family selection parts still in code for parity; dead `min_lam` fields kept for identity; the derivation softmax shares `Reduction::PairwiseProbability` (#199) but is not a `Selection::apply` decision |
| S2.2e-1 scoring (#194) | every transform's scores through one contract (`cycle::Scorer`: `when()`, `score`, `identity()`) and one check (`cycle::check_scores`: as many scores as asked, at proposal none NaN or +inf, after execution all finite), the derivation policy's own scores and the records' first scores included; a search refuses a scorer for the wrong time before anything runs (`SearchError::ScorerWhen`); a fitted address names its section (`AddressScorer`, `PolicyIdentity::Section`) | `AppliedScorer`, the `Scorer` alias, `Transform::score_applied`, the driver's own count and finite checks (`SearchError::ScoreCount`, `NotFinite`), `PolicyError::Count`; the capability address's closure scorer | a closure or a Python callable scores as `Caller` (untracked); typed errors become `String` at `propose` and `run_cycle`'s return, and at the Python edge (owed: typed to the boundary and S2.2e-1 review n2–n7 and q1–q2 by 18 Dec 2026) |
| S2.2e-2 numeric evidence (#195, merged 18 Dec) | one arithmetic for a derivation's score and its evidence (`quantity::scorer::Evidence`: the earlier Result's score, the bucket weights, the dense terms, in the scorer's order; `Evidence::check` bit for bit); req 40's rows carry every candidate's terms, rebuilt from the Result tree on the graph by a fresh copy of the read's own policy (`ReadPolicy::evidence`) and checked against the read's probabilities on the graph, under the caller's caps (`EvidenceCaps`; typed `RowsRefusal`) | the discarded scorer terms (condition 5's gap; req 40's research-side copy of the scorer is not needed) | a caller's policy gives no terms (refused, typed); the learned reads' evidence is S2.2e-3 |
| T1.2c derivations | one enumerator, executor, beam and refusal rule (`run_cycle` under `Search::EXHAUSTIVE`; `Invocable::classify`); the derivation policy is the driver's hook (`cycle::PolicyHook`), named by content id | the Builder (205 lines), `derive_with`, `too_large`, `cycle::invoke::refusal`, `quantity::supplied::apply`, the `ReadPolicy` Adapter, the whole-frame parse, `QuantityState::read` | `transitional::quantity_state` is test-only, quarantined (removal: T2); the numeric read's `NUMERIC_READ_MAX_EXPANSIONS` (removal: stated in the section at its next format version) |

## Implementation debt after convergence (2026-12-08, night)

The convergence tree is merged: #93, then main 28bb9ed. Two independent reviewers then looked for defects; every one they confirmed is fixed and tested. What remains below is debt: none of it blocks capability research. The earlier list in [review-2026-12-08.md](review-2026-12-08.md#remaining-technical-debt) still applies: closed-world loader, `python/research/`, native `ReadPolicy`, naming, sizes.

- **Incremental graph reads.** [Session migration](state.md#incremental-session-migration) removes the live array choice from the Rust session, CLI and Python. The test reference retains the comparison and full-sentence kernels still use arrays. Composed sessions are graph-only: their array path is retired, their document keeps no word array (its tokens are the graph's Token nodes), and the exact-context memory is a distribution step of the cycle that reads its context from those nodes (`qlm_block::exact::ExactMixStep`; every composed stage, spelling and the numeric read included, is now a step: `StepOperator`). A step's writes on accepting a word are a graph-write list (`qlm_block::cycle::apply_writes`: ensure Entity, add or replace edge; all or nothing). Update after #210 — legacy slot writes overwrite. Versioned spans are opt-in. Slot rules still use supplied token sets, and a word-keyed write refuses ambiguous identity.
- **Parallel streams: resolved.** `Document` holds only the graph (14 Dec); its word stream and `seen` index are gone.
- **Composed stages on the cycle.** Exact memory, mask evidence, the slot read, the open vocabulary (spelling) and the computation reads (numeric and Boolean) are steps of the cycle that read the working graph; `ComposeStage`, `TopStage` and `TopContext` are gone. A composition's order is one list (`compose::Entry`): its stages, the distribution steps among them, and the place of the open vocabulary; a session applies it as one list of steps (`PlacedStep`), and the placement count (`PlacedStep::after`) is gone. A checkpoint's steps section still names places (`base`, a stage, `end`): it is translated into the order, both ways. Remaining: the session cuts the order at the open vocabulary and caches the distribution below it; the numeric settlement writes through the shared graph-write list since S2.1 (17 Dec 2026), but some writes of a push still do not (the `prepare` rows and the read phase's rows, mentions and candidate edges; listed at `ComposedSession::last_writes`, a dated follow-up); the read's raw policy scores and ALU-refusal count are not on the graph (contract `NUMERIC-READ-CONTRACT-2026-12-13`, section F).
- **Cycle.**
  - With counted binding, an applied candidate runs twice, once when proposed and once when applied, and both runs are charged; effects also evaluate at proposal. Exhaustive binding (the numeric read) proposes without executing.
  - Unscoped `run_cycle` still lets sibling derivations commit versions of the same entity; this is documented, and `run_cycle_scoped` is the route that avoids it.
  - `cycle/driver.rs` and `cycle/types.rs` are close to 500 lines.
- **Capability address.**
  - Naive Bayes double counts correlated feature families, so partial features improve top-3 but not mean rank.
  - Features of value relations between bindings are absent.
  - A goal's declared type is read from an attribute named `type`, by convention.
- **Promotion.** Verification is a functional test only; there is no formal kind. A template id is relative to its constants, and `Provenance.constants` identifies the constants.
- **Learning.** Attention, story read, INT and the value tables still take class B credit ([credit-audit.md](credit-audit.md)). INT is kept, labelled as an excluded form. Its replacement route is selected named conjunctions.
- **Harness.**
  - `qualify.sh --out` must be a git-ignored directory.
  - Two criterion benchmarks are bimodal by build (route_at at 102,400 nodes; "F3 intervene one slot"). Both were waived with evidence. Building the bench profile with one codegen unit would remove the cause.

## Known gaps after the merge of 12 December 2026

Small, recorded at the merge; none changes a prediction.
- **Introspection.** `inspect()` is inconsistent on a model without attention.
- **Admission.** A policy for a reader the model does not have is accepted without warning. The composed session's own stages take no policy.
- **Failed pushes.** A failed request rolls back. A panic ends the session. Since #211 the public Python session also exposes `broken` as a property.
- **Model identity: fixed.** A model changed in memory has its own identity (`Model::derived_from`).
- **Readout input.** `readout_input()` also computes the logits, which a caller with its own table throws away.
- **Domains.** See [capabilities.md](capabilities.md#validated-domains-built-in-part).

## Reference models (frozen; must still reproduce)

| reference | what | number |
|---|---|---|
| cand-cr1-em | best pre-training candidate (Python stack over the engine) | TinyStories smoke ppl 19.68; bAbI-gen 37.4%; arithmetic 90.2% / fresh 90.5%; SVAMP 17.0%; GSM8K 1.29%; LAMBADA 4.5% |
| nr7-em native | engine composition checkpoint | parity with its Python candidate, except 1 ARC-Easy item |
| MID-CURRICULUM-001 | acquired capability library | 42 qualified capabilities |

### Position evidence (S2.2e-3, #197; live observation #204)

`ComposedSession::evidence(p)` and Python `session.evidence(p)` inspect the next id after
`p` pushed ids. Spelling pieces and END count. For a past position the boundary is immediately
before push `p`, including any interventions before that push. The live boundary includes all
committed transitions. Node ids belong to that reconstructed graph and epoch. The transition log
does not retain snapshots between several calls at the same id boundary.

This is observation of readout and selection. It uses a disposable reconstruction of the common
working graph and the composition's own policies, executors and ordered distribution steps.
It adds no learning, persistent evidence store or task-specific interpretation. The cost of a
query includes replaying its prefix. The frozen Python package has no such method.

- For block and story reads, follow `terms` in order, multiply each candidate's raw vector by
  its route weight and accumulate at its offset. The bit check is against `retrieved`, before
  any contextual projection or story distance maps. The resulting contribution is separate.
  The sentence START is a Sentence node. Inside a spelling these reads are cached and inactive.
- Step records name the operator content id. Copy includes places and successors. Selection
  reports the actual copy additions consumed by the mix, verified in order. Slot, value,
  Boolean, after-answer and in-word projections report NotCovered when active until source
  identities and settlement links are available. Exact records hit counts and the two weighted log
  terms before normalisation. Evidence records bias, ordered recency and context contributions,
  then the per-word topic term, checked against scores before mixing.
- `Session.next_with_evidence()` (#204) returns the distribution and the same report at a fresh boundary, from
  the ordinary read, with no replay; a repeated read refuses with `AlreadyRead`.
- Mask evidence, spelling and `Other` steps have no family and are skipped without a refusal
  (`compose/session/evidence/steps.rs`). A report's `covered` and `refused` together do not yet list every step.
- Numeric terms are reconstructed from graph Results by the policy that made the read.
  A caller policy without terms is refused. Inspect both `covered` and `refused`. This interface
  does not yet give all families the same candidate identity and address description.

### Graph addressing (A1–A3, #198; witnesses and per-entity settlement #202, #203)

These are policies of the address element. They read the document graph and keep no
semantic state. A read-only operator uses `ReadAddress::scores`, the checked implementation
behind `Address::address`. Weights, values and any execution stay with the existing selection
and program contracts. No optimisation or new task knowledge is involved.

- DenseBilinear supplies mapped rows to Bilinear. Copy supplies the newest address row and
  filters on each candidate's successor. Only the composed operator reads the graph. The
  standalone row fixture shares its distance kernel and the complete reduction after scoring.
- Spelling groups equal remembered spellings, keeping each occurrence. Typed scores the first
  Token of each group against the open Goal's row. Both copy and spelling restore Token order
  before normalising. This preserves the floating-point order of the original reads.
- The exact memory reads the Tokens before the position (`Preceding`), nearest first along the
  document's sequence edges. The prediction, its evidence and the fit's observation share one
  reading, which keeps the Token nodes beside their words. The whole chain is still validated.
- Slot reads walk numbered graph relations. Edge clocks are relative to the newest edge at
  each source. Max combines paths before focus and consumed nodes are excluded. Walk can
  also follow named relations between nodes of different kinds. An edge must exist on the
  graph. Equal values do not identify the nodes carrying them.
- No history is synthesised. A relation overwritten without a predecessor edge cannot be
  addressed later except through prefix replay. A test with supplied version edges establishes
  traversal, not the production of versions. The story path and its array reference remain
  outside this migration.

### Relationship interventions and provenance

The local effect probe supplies typed graph relationships and effect programs in
`tests/effects_support/relationship.rs`. The same Walk policy as the production slot
reader resolves the roles, with direct Follow parity. The test redirects the source of an
event to a different owner of an equal holding. It checks the old and new states, a separate
unrelated holding, the identity of the transfer amount and the queried Result's input edges.
A scalar caller cannot claim an operand node. A cycle-bound number is now read from its node
and recorded as a `derived_from` edge in the effect's region. The extra edge is charged
against the declared budget, and the event is discarded on refusal.

The composed regression in `tests/cases/slot_edit.rs` moves a single timestamped relation
between existing entities and back. The next-id distribution changes, then returns to the
same bits. A capability that constructs the original facts from text has not been shown.
The comparison read now walks one hop with edge time as weight. Its cosine threshold and
first-key question rule still project candidates onto word ids.
