# GRAPH-DEPENDENCE-001

How much does a relationship help predict the next token when the words, model
parameters and available resources are fixed?

## Run and retain

From the repository root with the Rust toolchain, Git and standard shell utilities,
choose a new output directory.

```sh
sh scripts/architecture/graph-dependence.sh /tmp/graph-dependence-v1
```

The Rust workflow runs the comparisons on pull requests and main. Archive the
artifact for each integration milestone with its integrated revision, compiler,
source hashes and independent review. A failed run has no completion digest.
Keep failed logs. A refusal never counts as zero loss. Delivery should retain
milestone artifacts beyond CI expiry and check train/evaluation disjointness
before qualifying any future fitted population.

## Development series v1

These are exposed synthetic regression fixtures. The tests use the existing
small model with seed 21 and supplied policies. All observations come from
production reads. No fitted checkpoint is qualified here. The benchmark adds
no acquisition entry point. Keep evaluation inputs outside training.

[The inventory](population.tsv) pins case names and scored token IDs in order.
Its SHA-256 is `1c03f0c4eceff87d43ebe8952b2f51e4a84d8da210ae0edcfd9f1c8923c08df0`.
The runner checks the complete inventory. Rust checks targets before scoring.
Review changes to fixture generation, policies and populations as new series.
Run the old and new series together at a transition.

| Population | Fixed intervention |
|---|---|
| Ownership | After 20 5 7 22 9 END, transfer class 0 from 7 to 5, then reverse the transfer. Predict 9. |
| Historical recall | Replace 9 with 15 at owner 7. Check both targets, the earlier version node and a separate edit at owner 27. Two versions can share a clock tick. |
| Removal | From independent copies of the ownership prefix, remove identity edges, current slot edges, both, or every edge except sequence and sentence membership. Keep rows and nodes. |
| Coreference and ordinary continuation | In the third repetition, resolve the occurrence at offset 2 to the earlier holder or to a new entity. Score 22, 9 and END. Check the support for 9. Repeat the assignment and add an unused edge in each state. Arithmetic is disabled. |
| Arithmetic | On the question about 3 and 4 keep two supplied Results, 3 and 10. Redirect the first operand between them. Score 7 and check the unused edge. |
| Computational reuse | The produced 7 from 3 and two occurrences of 4 has four ordered witnesses. Change only the second 4 to 5, check each witness and score the later 3. |
| Identifier invariance | Use reverse and rotation maps on a closed ownership graph, sorting the destination IDs of Tokens to preserve their relative order. Apply both inverses. Check the production slot read against the composed output. |
| Suspension | Unsupported until a production policy can suspend and resume. No substitute calculation. |

**Full permutation is untested pending F3.** The detached slot fixture cannot
detect a consumer choosing identity focus or the newest numeric token by allocation.
It rebuilds the fixture through public graph operations inside the integration test.
It remaps references, edge endpoints and dense owners, checks sparse features and
the cursor, and preserves Token insertion order. No permutation feature ships.
The separate F3 allocation test changes physical token order. Neither test
certifies every live session cursor or every read under arbitrary relabelling.
Detached graphs never enter a live session. Removal uses fresh unread sessions
through the test-only graph handle. This measures direct dependence with existing
rows held fixed. Earlier computation may already have encoded a relationship.
Logged semantic edits exercise the production edit route. The arithmetic fixture
injects Results and has no source text replay for those supplied nodes.

## Interpret the records

For each row in `results.jsonl`, paired arrays contain the reference then the
intervention. The reference for history/new is the corrected graph. The metric is
the mean of log2 p(reference target) minus log2 p(intervened target). A positive
value means the intervention hurt the target. Retain negative contributions.
Report zero probabilities as infinite or undefined without a floor. Inspect
per-position signs even when the mean is positive. For one position report
`probe_bits` with `bits_per_token` null. For several positions report the paired
mean with `probe_bits` null. Neither establishes a population estimate.

Count a vector as changed for any bit difference. A top-one tie scores zero.
Directional comparisons require a strict target decrease in the declared order.
Equality controls require bit identity. The interaction is the joint removal
loss less both individual removal losses. Paths can interfere and overlapping
cells reuse positions. Never add their scores or claim independent samples.
The release tests report elapsed microseconds including fixture and evidence work,
plus step work where available. Permutation time covers the isolated read.
These costs do not estimate deployment latency.

The guardian reviews authority, information loss and causal controls on the
integrated revision. Delivery reports quality, generalisation, resource use,
coverage and refusals separately. Require a fresh held-out series and uncertainty
over independent documents before drawing model-level conclusions. The sign of
an individual change is informative. There is no monotonic loss target.

## Development probes

The [records](development-v1.jsonl) on the F3 stack use supplied policies.
The revised detached fixture matches the original target losses and changed counts.
The following comparisons overlap. Each single-token score is a probe.

| Case | Paired positions | Changed vectors | Probe Δ bits | Mean Δ bits/token |
|---|---:|---:|---:|---:|
| Ownership, remove all semantic edges | 1 | 1 | 0.613657 | — |
| Remove slot edges | 1 | 1 | 0.613657 | — |
| Remove identity edges | 1 | 0 | 0 | — |
| Remove both | 1 | 1 | 0.613657 | — |
| Redirect the supported word | 1 | 1 | 0.381104 | — |
| Resolve to the new entity only | 3 | 3 | — | 0.103285 |
| Resolve to the holder only | 3 | 0 | — | 0 |
| Redirect the arithmetic operand | 1 | 1 | 3.580916 | — |
| Replace the second parent | 1 | 1 | 0.151053 | — |

Both identifier permutations, both inverses, repeated assignment, the unrelated
owner, inverse transfer and all unused-edge controls preserved every prediction bit.
In the three-token new-entity comparison the two neighbours each improved by
0.035624 bits, while the supported word lost 0.381104. The aggregate can hide
opposing effects. This example alone cannot identify a learned suppression policy.
