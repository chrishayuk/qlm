# Model, working state and execution history

Proposed acceptance contract for [Knotrail consolidation](knotrail.md) under [#322](remediation-322.md). Pending review. This describes logical obligations. It neither selects a wire format nor authorises a migration.

**Preserve every operation whose effects can change future computation, eligibility, provenance or resource accounting in reconstructible execution history.** A returned prediction can have those effects. Equivalent continuations have to stay equivalent under the supported edits and queries, including the next observation.

## Three views of one execution

| View | Authoritative content | Invalid reuse |
|---|---|---|
| Model graph | Immutable model identity, acquired programs, relationships, operand roles, ordered uses, policies, supplied versus learned origin and numerical contract | A changed binding, dependency, arithmetic order or incompatible execution layout |
| Working graph | Session and revision, distinct occurrences and origins, active relationships, live results, alternative witnesses, retained references, unresolved demands and their captured dependencies | An edited source or order, lost identity, changed eligibility, invalid capture or a different revision without a validity witness |
| Execution history | Ordered committed operations, their scope and parent revision, input references, request kind, effective settings, outcomes and observable effects | A missing request, changed ordering, substituted occurrence, unrecorded refusal effect or a different accounting contract |

These views share identities. History uses the existing session transitions. A storage index may accelerate a view only while it can be validated against the authoritative inputs. Native programs require no tensor representation. External payloads, when used, must resolve against the pinned model.

## Replay boundary

At the base revision, [the composed session log](../../crates/qlm-block/src/compose/session/log.rs) exposes committed transitions. [Reconstruction](../../crates/qlm-block/src/compose/reconstruct/replay.rs) distinguishes next-distribution, base, named-row and word-start reads, pushes, interventions and derivation settings. Preserve request order, multiplicity, origins, logical edit keys and the outcome of a word-start refusal that kept writes. The [numeric read report](../../crates/qlm-block/src/compose/read_log.rs) lists only reads that kept a goal. It cannot replace the transition log.

A prefix checkpoint must bind model, caller limits, numerical policy, working revision, transition boundary and the exact dependencies it covers. Resolve source identity through its occurrence and revision. A repeated local revision number after undo, a matching token sequence or an equal pending address cannot authorise reuse. Reject unsupported events before publication. Prove any event elision against every supported downstream observation, including charged work. A bit on a token cannot generally encode requests before the first token, multiple kinds of read or their order.

QLM determines whether a change invalidates a derived row, bound reference, pending consumer or prediction. Knotrail can expose changed ordered uses, inverse edges and parent revisions. Include removed uses as well as added uses. Invalidate the transitive dependants before any read. Resume a consumer only after validating its capture, including dependencies on missing evidence. Preserve independent witnesses when results have equal values.

## Commit and recovery

1. Pin the expected head and model. Stage graph changes, dependency repair, pending work and history against that snapshot. Keep the old state readable.
2. Validate the reconstructed state and budget before publication. Account separately for successful logical work, actual inspection, retained storage, reconstruction, rejected work and rollback. Replaying a historical charge must not debit the live caller twice.
3. Publish one durable head binding all three views by expected-parent comparison. A stale writer discards its draft. If the result of a commit is uncertain, reopen and validate the durable head before retrying or answering. A reader must never see mixed revisions.
4. Cancellation before commit leaves the previous head usable. Recovery after commit reconstructs the new head even if the process exited before replacing its cache. An inverse edit creates a fresh revision with the restored logical content and inspectable ancestry.

## Required controls before retirement

- Compare full replay with incremental execution at a pending read, after a later wake, after an unrelated edit and after reversal. Compare graph structure, story stores, every probability bit, invocation receipts, pending references, origin, transition order and cost fields independently.
- Include a prediction between otherwise identical pushes. Remove it in a negative control. Verify that a cost-only difference is caught even if the final scores agree. Exercise repeated reads, base versus next, named rows, refused reads, changed settings and origin-only edits.
- Replace unequal earlier payloads while retaining the same pending address. Require the old wake to resolve only the valid branch. Exchange equal occurrences and address each separately after restart.
- Interrupt every exposed staging and publication boundary. Test true engine limits plus storage and delivery limits, stale parents, concurrent readers, process restarts and ambiguous commit outcomes. Record which boundaries lack observation or cancellation.

Engine owns semantics and the [B5.6 consistency test](knotrail.md). Knotrail owns structural storage and transaction primitives. Retire a private implementation only after its consumers use the qualified shared path and independent review confirms the old authority is gone.
