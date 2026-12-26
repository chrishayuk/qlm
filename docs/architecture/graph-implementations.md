# Graph implementation inventory

The [historical register](completion.md) counts 37 overlapping behaviors.
This separate census counts QLM-owned graph algorithms and stores. A row needs
a distinct invariant, test and removal criterion. Group aliases and callers with
their implementation. Exclude pure numerical decisions, transport, tests and
the ordered visitor already transferred by #378. Source links identify the
[baseline](https://github.com/chrishayuk/qlm/tree/3855113b5b3b1817ce901636aa3ae6a15f21b02d) across all 13 crates.

The baseline has 71 rows including 44 structural or shared candidates.
[W09](knotrail.md#w09-live-incoming-index) moved incoming indexing to Knotrail
0.3.0 in [#379](https://github.com/chrishayuk/qlm/pull/379), leaving 70 rows.
[W08](knotrail.md#w08-live-outgoing-index) moved outgoing indexing to 0.3.1,
leaving 69 rows. [W10 and W15](knotrail.md#directed-chains-and-typed-transactions)
transferred structural chain traversal and the reversible log, leaving 67 rows.
[L16](knotrail.md#cycle-checks) transfers cycle detection over planned and
resident edges, leaving 66 rows. [W07](knotrail.md#dense-row-ownership) transfers dense row
ownership and lookup, leaving 65 rows. [W02, W04, W05 and W06](knotrail.md#names-attributes-and-postings)
transfer type names, the exact attribute index and both feature postings,
leaving 61 rows. [L19, L20, L28 and L29](knotrail.md#walks) transfer four
traversals, leaving 57 rows. [L34](knotrail.md#sequence-groups-and-contract-reachability)
transfers contract reachability. L02 is deleted without a
replacement. This leaves 55 rows including 29 structural or shared candidates.
Preserve IDs when rows retire. Engine owns the remaining implementations and the exit tests below.

## What must stay in QLM?

For each new or changed mechanism, explain why it needs knowledge of language,
learning, reasoning or computational meaning. If the rule can be specified
without that knowledge, take the contract to Knotrail. Record the missing
primitive, its QLM owner and the differential test that permits deletion.
A semantic policy may remain after its index, scheduling or rollback moves.

## Simplification measurements

Use the same boundaries on both revisions. The rows below overlap and must
not be added. A count of caches or ordered operations does not establish duplication.

| Measure | 3855113b | This tree | Scope |
|---|---:|---:|---|
| Graph implementations | 71 | 55 | Rows below plus L02, L34, L19, L20, L28, L29, W02, W04, W05, W06, W07, W08, W09, W10, W15 and L16 on the baseline |
| Index responsibilities | 15 | 9 | All Index rows, including acquisition |
| Private outgoing indexes | 1 | 0 | W08 removed, one indexed row per source retained |
| Private incident indexes | 1 | 0 | W09 implementation deleted, one row per destination retained |
| Incoming production code lines | 124 | 0 | Nonblank, non-comment lines in incoming.rs before its test module. One import declaration was replaced by one type alias |
| Cache responsibilities | 11 | 10 | L02 removed. Derived state requires a separate producer and lifetime audit |
| Traversal responsibilities | 12 | 6 | W10, L16, L19, L20, L28 and L29 removed. QLM decides membership and dependency roles |
| Mutation responsibilities | 5 | 4 | W01, W16, L12 and L15. QLM still defines typed inverses |

Track duplicate state by identifying both producers of the same logical fact,
their invalidation events and the surviving read after disabling one producer.
For independent execution paths, count separate dispatch and completion rules.
For schedulers, identify who orders ready work and decides whether to resume.
For transactions, identify each owner of publication and rollback. Scheduling and the semantics
of an inverse remain with QLM. The 37 historical obligations remain open.

## Deleted responsibilities

* **L02** [previous word slice](https://github.com/chrishayuk/qlm/blob/dd4b79a4795f2eb95195ea6fc86f8302d54f1009/crates/qlm-block/src/token_graph/mod.rs).
  A session kept a second list of its words and compared it with the Token
  nodes after an edit. Each caller now reads the Token nodes. No prediction,
  fit or inspection used the list.
  Rust callers of `Session::tokens` now receive an owned `Vec<usize>` on each call.
  Store it once per observation when several reads need the same snapshot.
  Materialisation takes linear time and space in sentence length.
  Replace `graph.sentence_matches(ids)` with `graph.sentence_tokens().as_slice() == ids`.
  The Python getter still returns a list.

## Measured and kept

Each mechanism was switched off and the release suite was run on the
tree that combines #388 and #392.

* **L01.** Three tests failed, all of them tests of the proof itself. Without the proof every append walks
  the sentence. Appending 4,096 words took 403 µs a word instead of 12, and
  10,240 words took 899 instead of 10, on a loaded machine.
* **L31.** One test failed. Replay after a correction to one identity ran out of the
  eligibility dependency budget.
* **W17 and L30.** 21 tests failed. They stand or fall together, because the
  receipt check is the only caller that stores a proof over several nodes.

## Transferred structural responsibilities

* **L34** [previous contract walk](https://github.com/chrishayuk/qlm/blob/dd4b79a4795f2eb95195ea6fc86f8302d54f1009/crates/qlm-block/src/execution_contracts.rs).
  Knotrail owns the queue and the marks. QLM resolves every plan first and
  refuses a contract that no program uses. A contract shared by several
  programs is now visited once and not once for each nesting.
* **W02** [previous interning](https://github.com/chrishayuk/qlm/blob/971b9946668f3c851a00b744bfa84f6f16304689/crates/qlm-wgraph/src/node.rs).
  Knotrail numbers names, takes the newest back and tells whether a number
  still means the same name in a clone. QLM sets the width of an id and
  refuses the name after the last one. The old code wrapped and gave that
  name the first id again.
* **W04 and W05** [previous postings](https://github.com/chrishayuk/qlm/blob/971b9946668f3c851a00b744bfa84f6f16304689/crates/qlm-wgraph/src/graph.rs).
  Knotrail owns values, owners and first-seen order. QLM owns the weights,
  admission, pruning and the order of the sum. A pruned token value keeps
  its place and a released typed value does not.
* **W06** [previous attribute index](https://github.com/chrishayuk/qlm/blob/971b9946668f3c851a00b744bfa84f6f16304689/crates/qlm-wgraph/src/state.rs).
  Knotrail owns the reverse lookup and drops values that nobody holds.
  QLM owns the attributes and reports each change, including undo and
  region closure.
* **L19 and L20** [previous lifetime walks](https://github.com/chrishayuk/qlm/blob/971b9946668f3c851a00b744bfa84f6f16304689/crates/qlm-block/src/cycle/selection/lifetime.rs).
  Knotrail owns the queue, the marks and the order. QLM decides which
  relations are dependencies, where a holder stops the walk and what each
  step costs.
* **L28 and L29** [previous commit walk](https://github.com/chrishayuk/qlm/blob/971b9946668f3c851a00b744bfa84f6f16304689/crates/qlm-block/src/cycle/selection.rs)
  and [repoint guard](https://github.com/chrishayuk/qlm/blob/971b9946668f3c851a00b744bfa84f6f16304689/crates/qlm-block/src/compose/graph_edit.rs).
  QLM decides what a commitment writes and which target is refused.
* **W07** [previous dense store](https://github.com/chrishayuk/qlm/blob/b4923d566b6d63cb09cd57f2121c7fad7a0dc432/crates/qlm-wgraph/src/dense.rs).
  Knotrail owns both directions of lookup and row storage. QLM sets width,
  value range, region lifetime, admission limits and reduction order. Verify
  missing rows, layout, bit identity, rollback and allocation on region close.
* **W10** [previous chain](https://github.com/chrishayuk/qlm/blob/a323f1ec7d7457c56d288bc7a9f23492bab0f0da/crates/qlm-wgraph/src/sequence.rs).
  Knotrail finds the start, follows the links and checks coverage and
  multiplicity. QLM supplies the complete population and checks token kinds
  and unique membership. The original stronger goal of refusing malformed
  links before **any** visitor runs remains open. Both implementations can
  visit a prefix. A failed fold must discard it before using the result.
* **W15** [previous journal](https://github.com/chrishayuk/qlm/blob/a323f1ec7d7457c56d288bc7a9f23492bab0f0da/crates/qlm-wgraph/src/state/journal.rs).
  Knotrail owns the log, admission against reserved space, commit and
  reverse iteration. QLM owns graph marks, typed inverses, eligibility,
  charges and external receipts. The exit test remains atomic slot, rank
  and proof restoration at every budget and cancellation cut.
* **L16** [previous reverse cycle check](https://github.com/chrishayuk/qlm/blob/6e0d89b22b77716bf50ffb3d495730657609653e/crates/qlm-block/src/cycle/writes/acyclic.rs).
  Knotrail owns the reverse search, visited sets and common-target reuse.
  QLM defines dependency roles, excludes superseded identity links and
  charges each visit. The forward oracle remains test-only. Counting all
  adapter code, the module went from 103 to 69 nonblank, non-comment
  production lines in #384. Declaring the resident type brings this to 70. No additional persistent index.

## Historical review against 0.3.1

* **W10.** Both directions now use Knotrail indexes. QLM validates a unique
  sentence membership, a single in-scope head, endpoint kinds, successor
  multiplicity and coverage. A chain can cross a sentence boundary. A typed
  iterator alone cannot decide where the sentence ends. Before transferring
  structural validation, compare missing links, cycles, disconnected members,
  duplicate endpoints and visited prefixes before refusal.

  Against #379, a local differential check covered three equal tokens,
  all 512 directed adjacency masks including self-links, 27 assignments
  to two sentences or no sentence, and forward and reverse insertion.
  All 27,648 records matched including visited prefixes, document and
  sentence results and exact errors. Within either build, reversing insertion
  changed the first malformed diagnostic in 4,484 of 13,824 pairs. Only
  the error text differed. Preserve the first detected fault for a given
  edit history when considering a shared validator.
* **W01–W07 and W15–W17.** At 0.3.1 no enabled API supplied live typed identity, reversible
  edits, region remapping or negative dependency proofs. Require rollback across
  reused IDs and invalidate when a previously absent relationship arrives.
* **Deferred execution.** Experimental [waits](https://github.com/chrishayuk/knotrail/blob/a32b36e0fd34e474e501d293a3ad8568565392aa/src/compute/operation.rs)
  can propagate pending inputs. [Evolution](https://github.com/chrishayuk/knotrail/blob/a32b36e0fd34e474e501d293a3ad8568565392aa/src/compute/evolution.rs)
  applies proposals on the next tick. Test same-demand reactivation, evidence
  withdrawal, occurrence eligibility and cold history against QLM. Its
  [limits](https://github.com/chrishayuk/knotrail/blob/a32b36e0fd34e474e501d293a3ad8568565392aa/src/compute/refusal.rs) cannot substitute for QLM's
  per-visit cancellation, first refusal and retained-value ceilings.
* **Historical budget prototype.** [Knotrail #12](https://github.com/chrishayuk/knotrail/pull/12)
  was tested separately with compute enabled. In a separate QLM diagnostic adapting the [wake-chain fixture](https://github.com/chrishayuk/knotrail/blob/65fe399bd98996d1fc68c18bc9e6d5a198622587/tests/budget.rs),
  every smaller physical read limit refused atomically at lengths 2, 4, 8
  and 16. All 104 retries matched the unrestricted result and work. Logical
  reads were 1, 3, 7 and 15. Physical reads were 4, 12, 28 and 60.
  In a separate two-node control, both independent callbacks ran when the
  first returned an error, even with one worker. No tick committed. The
  [wave executor](https://github.com/chrishayuk/knotrail/blob/65fe399bd98996d1fc68c18bc9e6d5a198622587/src/compute/pass.rs)
  at that revision reported the first error after running the wave.
  [Version 0.6.0](knotrail.md#qualification-at-060) stops at the failing
  `run` call with one worker. Earlier cost calls still cover the wave.
  Preserve L23 until refusal order, work after
  failure, peak retention and retry all match.
* **Persistence.** Snapshot, ordered2, compute, query and SQLite remain disabled.
  Preserve independent order keys, revision lineage, demand history and
  [computational identity](execution-history.md) before migrating storage.

## Remaining responsibilities at 0.7.3

The [0.6.0 qualification](knotrail.md#qualification-at-060) retains L23.
For **W16**, [closure and renumbering](knotrail.md#region-closure) are transferred.
Reindexing of edges and attributes remains. For **W17**, verify that newly
present evidence invalidates a proof of absence across rollback and ID reuse.


| Disposition | Count | Decision |
|---|---:|---|
| Extend | 4 | A reusable structural facility is missing or still needs qualification. |
| Shared | 25 | A structural portion could move. QLM retains semantic checks, numerical order or lifecycle rules. |
| QLM | 26 | Model interpretation or execution owns the invariant. Review duplication within QLM separately. |

| Review area | Count |
|---|---:|
| Cache | 10 |
| Dependencies | 15 |
| Identity | 8 |
| Index | 9 |
| Mutation | 4 |
| Persistence | 3 |
| Traversal | 6 |

## qlm-wgraph (8)

| ID | Area | Decision | Responsibility | Evidence required |
|---|---|---|---|---|
| W01 | Mutation | Extend | Typed node and edge storage, direct writes and local revision · [state.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/state.rs) | Atomic budgeted edits with stable handles, exact attributes and tracked write revisions |
| W03 | Index | Extend | Token sequence population. What follows a token is read from the next token · [graph.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/graph.rs) | Keep token positions distinct from allocation and preserve sentence counters |
| W11 | Dependencies | Shared | Occurrence runs, pinned spans and repair · [occurrence.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/occurrence.rs) | QLM defines gaps and eligibility. Compare stale refusal and repair after edits |
| W12 | Index | Shared | Typed sequence grouping · [policies.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/policies.rs) | Preserve first appearance and bitwise key equality including signed zero |
| W13 | Index | Shared | Numbered rows and clock · [policies/numbered.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/policies/numbered.rs) | QLM owns functional absence and selection. Compare charges at every miss |
| W14 | Traversal | Shared | Weighted frontier and trace · [path.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/path.rs) | QLM owns convergence and duplicate policy. Compare path order, witnesses and cuts |
| W16 | Mutation | Extend | Region reindex, budgets and nesting · [region.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/region.rs) | Preserve outgoing slot order and incoming reconstruction on commit |
| W17 | Dependencies | Extend | Subscribed graph proofs · [state/validation.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-wgraph/src/state/validation.rs) | Watch negative evidence, invalidate on matching new edges and restore on undo |

## qlm-block (32)

| ID | Area | Decision | Responsibility | Evidence required |
|---|---|---|---|---|
| L01 | Dependencies | Shared | Prefix order proof · [token_graph/order.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/token_graph/order.rs) | Prove each append and fall back to authoritative walk after external edits |
| L03 | Cache | QLM | Pending prediction · [session.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/session.rs) | Demand-sensitive distribution and invalidation before next push |
| L04 | Cache | Shared | Story counts, history and recent window · [story/state.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/story/state.rs) | Match exact counts, recency, distinct order and END effects after edits |
| L05 | Traversal | Shared | Admitted story fold · [story/admission.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/story/admission.rs) | Keep position, origin and completion eligibility through revision |
| L06 | Cache | QLM | Sentence terms · [story/mod.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/story/mod.rs) | Rebuild numeric terms on relevant history changes with identical arithmetic |
| L07 | Cache | QLM | Story context · [story/read.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/story/read.rs) | Match held context and every future use after reorder |
| L08 | Cache | QLM | Story decay · [story/session.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/story/session.rs) | Recompute origin-aware decay and preserve read order |
| L09 | Cache | QLM | Occurrence role filter rows · [session.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/session.rs) | Preserve role-specific recurrence and reset semantics |
| L10 | Cache | QLM | Composed distribution regions · [compose/session.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/compose/session.rs) | Retain intermediate evidence through downstream demand and release |
| L11 | Identity | Shared | Logical keys, stamped nodes and epochs · [compose/reconstruct/identity.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/compose/reconstruct/identity.rs) | Reject stale and foreign handles across reassembly and local ID reuse |
| L12 | Mutation | Shared | Session transitions and atomic edits · [compose/session/log.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/compose/session/log.rs) | Preserve prediction demands, refusal effects and exact edit order |
| L13 | Persistence | Shared | In-session replay, alignment and adoption · [compose/reconstruct/replay.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/compose/reconstruct/replay.rs) | Rebuild at every cut, compare references, future behaviour and accounting |
| L14 | Dependencies | QLM | Distribution producer order · [compose/steps.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/compose/steps.rs) | Preserve named reads, aliases, missing producer and forward reference rules |
| L15 | Mutation | Shared | Write plan and preflight · [cycle/writes.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/cycle/writes.rs) | Preserve pins, new references, admission and refusal atomicity |
| L17 | Identity | Shared | Reference uses and revision membership · [cycle/identity/revisions.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/cycle/identity/revisions.rs) | Preserve distinct equal-valued references, pending uses and as-of queries |
| L18 | Dependencies | Shared | Eligibility and memoized ordered use walk · [cycle/selection.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/cycle/selection.rs) | Do not merge distinct witnesses. Charge shared work once |
| L21 | Dependencies | QLM | Retained result validation · [cycle/invoke.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/cycle/invoke.rs) | Preserve domain checks, offers and applicability on later uses |
| L22 | Identity | Shared | Slot as-of chains shared with effects and state · [slots/versions.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/slots/versions.rs) | Retain history and resolve at the right point in time |
| L23 | Dependencies | Shared | Deferred wake and peer ordering · [slots/deferred/wake.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/slots/deferred/wake.rs) | Only valid captured dependencies wake. Preserve peer order and work on refusal |
| L24 | Identity | QLM | Numeric operand uses · [quantity/graph/uses.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/quantity/graph/uses.rs) | Preserve ambiguous roles and ordered independent operand positions |
| L25 | Dependencies | QLM | Scoped call dependency lowering · [invoke/scoped/wiring.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/invoke/scoped/wiring.rs) | Respect branch guards, operand order and dormant branches |
| L26 | Dependencies | QLM | Pending consumers and attempts · [invoke/scoped/state.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/invoke/scoped/state.rs) | Retain refusal reason, retry eligibility and precise reactivation |
| L27 | Index | Shared | Fit read graph CSR and CSC · [fit/values/mod.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/fit/values/mod.rs) | Both directions must preserve original reduction order and objective inputs |
| L30 | Dependencies | Shared | Post-write receipt validation · [cycle/selection/verified.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/cycle/selection/verified.rs) | Match full proof after edits including negative dependencies |
| L31 | Cache | Shared | Validated head reuse · [slots/mod.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/slots/mod.rs) | Prove same heads, ordinals and budget on every read and failed edit |
| L32 | Dependencies | Shared | Pinned destination support · [slots/retention.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/slots/retention.rs) | Preserve distinct destinations and protection during settlement |
| L33 | Identity | QLM | Model capability resolution · [model_library.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/model_library.rs) | Preserve content references, model scope and program provenance |
| L35 | Cache | QLM | First pass rows and current position · [token_graph/mod.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/token_graph/mod.rs) | Preserve position mapping, transient current row and invalidation across prefixes |
| L36 | Traversal | QLM | Scoped stream arrival validation · [invoke/scoped/stream.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/invoke/scoped/stream.rs) | Verify subject role and prior object before payload, including ambiguous requests and stale subject or basis between arrivals |
| L37 | Index | Shared | Packed exact-memory order rows · [exact/mod.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/exact/mod.rs) | Ranges, left extensions, document limits and reconstruction must match |
| L38 | Dependencies | QLM | Lexical links and retirement · [lexical.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/lexical.rs) | Keep detached evidence, shared form uses and last-use retirement distinct |
| L39 | Index | Shared | Model reference to vocabulary rows · [lexical.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-block/src/lexical.rs) | Reject collisions and width drift. Unknowns give no row. Rebuild on vocabulary change |

## qlm-program (9)

| ID | Area | Decision | Responsibility | Evidence required |
|---|---|---|---|---|
| P01 | Index | Shared | Program graph storage and validation · [graph.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/graph.rs) | Preserve typed nodes, valid edges, entry and bounded execution |
| P02 | Identity | QLM | Relabel registers and control references · [compose.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/compose.rs) | Preserve control transfers, call identities and operands |
| P03 | Traversal | QLM | Complete program control traversal · [exec/control.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/exec/control.rs) | Preserve exact read, write, refusal and step order |
| P04 | Traversal | QLM | Labelled transition execution and verification · [rules.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/rules.rs) | Match traces, ambiguity and missing rule semantics |
| P05 | Identity | QLM | Canonical program identity · [capability.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/capability.rs) | Preserve reachability, renaming rules and raw identity |
| P06 | Dependencies | Shared | Library DAG and closure · [capability.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/capability.rs) | Preserve content ID, expansion, dependency depth and merge refusal |
| P07 | Persistence | QLM | Portable program codec · [capability/json.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/capability/json.rs) | Round-trip typed graph and explicitly reject unsupported declarations |
| P08 | Dependencies | QLM | Per-call contract plans · [contract/plan.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/contract/plan.rs) | Preserve operation matching and admissible memory access |
| P09 | Identity | QLM | Ordered template references · [template.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-program/src/template.rs) | Round-trip order, structural identity and operand multiplicity |

## qlm-synth (5)

| ID | Area | Decision | Responsibility | Evidence required |
|---|---|---|---|---|
| S01 | Dependencies | QLM | Unresolved control and resumption · [partial.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-synth/src/partial.rs) | Compare suspended search and bounded refinements |
| S02 | Index | Shared | Term arena and reachable lowering · [term.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-synth/src/term.rs) | Preserve needed subgraph, witness identity and order |
| S03 | Index | QLM | Per-example value classes · [observe.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-synth/src/observe.rs) | Preserve equivalence over declared examples without conflating uses |
| S04 | Cache | QLM | Scoped call memo · [cache.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-synth/src/cache.rs) | Verify scope, logical work and invalidation on input change |
| S05 | Traversal | QLM | Ready ordering of acquired templates · [compose.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-synth/src/compose.rs) | Content-ID ties and ordered first use must survive permutation |

## qlm-format (1)

| ID | Area | Decision | Responsibility | Evidence required |
|---|---|---|---|---|
| F01 | Persistence | Shared | Checkpoint manifest and native reconstruction · [native.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-format/src/native.rs) | Verify logical identity, named arrays where used, version and provenance rejection |

## Crates with no independent graph mechanisms

| Crate | Entry point | Boundary |
|---|---|---|
| qlm-alu | [value.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-alu/src/value.rs) | NodeId is a typed carrier. No independent graph lookup. |
| qlm-api | [rpc.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-api/src/rpc.rs) | Request lifecycle and handles delegate graph execution to block. |
| qlm-cli | [run.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-cli/src/run.rs) | Dispatch, input order and display use the existing session. |
| qlm-metrics | [run.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-metrics/src/run.rs) | Reports and run files record results without controlling graph state. |
| qlm-python | [stamped.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-python/src/stamped.rs) | Bindings guard handles against the shared epoch contract. No independent graph store. |
| qlm-server | [lib.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-server/src/lib.rs) | Transport and request routing delegate to the API. |
| qlm-step | [lib.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-step/src/lib.rs) | Machine trace and register replay concern instruction state, outside structural graph ownership. |
| qlm-store | [lib.rs](https://github.com/chrishayuk/qlm/blob/3855113b5b3b1817ce901636aa3ae6a15f21b02d/crates/qlm-store/src/lib.rs) | Bounded registers and cells carry references without maintaining a graph index. |
