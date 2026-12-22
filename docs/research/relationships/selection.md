# Bounded selection and ties

Review targets at `42a37bc8`. A stable order can be reproducible while
still depending on incidental allocation. Test each bounded decision at the
point where it grants or denies work.

## What must survive consolidation?

| Property | Compare across allocations of the same logical graph | Failure signal |
|---|---|---|
| Score invariance | Align by logical witness, role, direction and revision before comparing score bits. | A semantically irrelevant renumbering changes a score. |
| Selection invariance | Compare which eligible witnesses receive work at the same bound, their costs and retained alternatives. | A storage permutation alone changes access to execution. |
| Semantic sensitivity | Hold identifiers fixed and exchange a relevant relationship. Require the appropriate operand or operation to change. | The answer follows position or ID, or the claimed decisive edge is ignored. |

Preserve token order, role order, genuine chronology and declared semantic
priorities. Report execution, selection, commitment and retention separately.
An identity-based tie-break may stabilise ordering but cannot demonstrate
applicability. Never infer a unique winner from a tie cut by budget.

## Discriminating fixture

Offer 32 eligible programs. Give two distinct higher scores and tie the other
30. Set the invocation limit to five. Require an admissible binding for each.
Compare the admitted program identities under independent changes to allocation
and offered order. Record which order the actual caller uses. Under independent
uniform permutations each tied candidate has probability 3/30 of inclusion.
The expected number never admitted across 16 permutations is 30 × 0.9^16,
about 5.56. This is a reference calculation, not an acceptance threshold.

Check a separate case with a known useful program inside the tie and report
actual downstream success. A changed admitted set alone cannot establish a
changed answer. Keep semantic reversal independent of the permutation test.

## Bounded selection review map

These sites are review targets. Paths are relative to [crates](../../../crates/).

| Site | Current ordering and boundary | Next discriminating check |
|---|---|---|
| qlm-wgraph/src/address.rs | sorted aggregates by node and orders ties by local ID. Norm::TopK keeps a prefix of its input. | Exchange allocation across the cut. Verify retained witnesses and downstream read, including a duplicate path. |
| qlm-block/src/capability_address/nodes.rs and invoke/enumerate.rs | Address sorts by node ID. Invocation breaks ties by offered index and counts admitted bindings at top_caps. | Cross allocation with fixed and permuted offers. Track unexamined candidates, refused bindings and actual calls independently. |
| qlm-block/src/cycle/{mod,effect,dense}.rs | by_score breaks ties by index before top_effects or top_maps. | Permute otherwise interchangeable declarations while preserving program identity, type eligibility and score alignment. |
| qlm-block/src/cycle/driver.rs | Proposal ties include operation, operands and parent index. Applied beam counts applications. Parent beam truncates stable score order. | Compare both cut policies and scoring times separately. Trace the first parent or branch that loses work, including pre-cut deduplication. |
| qlm-block/src/cycle/scoped.rs | scope.keep retains a prefix of accepted chains. The driver sorts on verdict, score and template identity. | Check later demand for an equally scoring witness outside that prefix. Separate current prediction from historical reachability. |
| qlm-synth/src/address.rs | Equal probe scores retain caller order. Incomplete probing clears scores before keep truncation and records a cut. | Compare complete ties and exhausted probes independently. Preserve the incomplete status and charge every attempted call. |
| qlm-block/src/{attention,memory,route}.rs | Indexed top-k reads may use sequence or model order. | First establish which ordering is semantic. Never treat a chronology change as a pure graph permutation. |

For each site, freeze the eligible set and test a cap below, inside and above
the tied group. Vary allocation alone, offered order alone, then both. Compare
a strict winner, exact tie, near tie and masked rival. Record aligned scores,
pre-cut rank interval, admission, reason for omission, actual work, effect,
consumer, full row, retained evidence and search completeness. Verify clean
forks, sham, restoration, independent replay and refusal under insufficient
budget. No change to a selector is proposed by this inventory.
