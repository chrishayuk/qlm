## 6. Equal pasts, incompatible futures

This is the strongest evidence for distinguishing computational equivalence from referential equivalence. An anonymous operator determines how to move a value through a record with three participating fields. The simulator uses two simultaneous directed moves, first field to second and second to third, after a hidden role permutation. If the sources coincide, a hidden priority determines which move wins. Training keeps the fields distinct. Flipping every priority produces identical observations and training labels. Both simulators see exactly the same contrast scene, but their correct outputs differ. **Any deterministic forced choice with no further information can average at most 50% on the paired contrasts.** More of the same training distribution cannot resolve this.

The learner gets a marked operator channel, cardinality, state register, order and three candidate fields. It gets neither the permutation nor the priority bits. It constructs all 2,404 decision lists of zero to two equality tests per operator, with arbitrary compared slots, destinations and defaults. On four-event training batches these became 148 classes of distinct complete occurrence maps. A time-indexed version of the same domain solver found one tuple of classes in all 96 three-operator fits with 48 demonstrations. Within each tuple, two syntactic alternatives per operator gave eight compatible programs. All matched all training labels. The one-guard control returned no solution on 32 fits.

All eight programs agreed with the correct history on novel ten-event episodes with the withheld ordered pair and distinct fields. Before further feedback, forced accuracy was 91.1% with naturally occurring collisions, yet just 48.3% on deliberate conflicts. All sets contained both twin answers and none unanimously resolved a conflict. Arbitrarily collapsing each class would have claimed unanimous support on every such example.

| Deliberate conflicts, 96 matched fits | No new answers | Three | Eight | Twelve |
|---|---:|---:|---:|---:|
| Keep all and query the best predicted split | 48.3 | 86.8 | 99.7 | 100.0 |
| Keep all and favour the most repeated fields | 48.3 | 59.7 | 76.4 | 84.0 |
| Keep all and query at random | 48.3 | 53.1 | 61.5 | 69.8 |
| Ask only about distinct fields | 48.3 | 48.3 | 48.3 | 48.3 |

The median first singleton arrived at four selected questions. The explicit arm kept asking to twelve. At twelve its advantage over the duplicate-count heuristic was 16.0 points, approximate range 11.8–20.2. The same model then got all tested new mixed-collision histories right. This requires an informative menu and an oracle response. The graph cannot manufacture the missing bit.

**Same evidence, early commitment.** Give the collapsed learner the exact selected questions and responses up to its first contradiction. With no mechanism to recover lost candidates, 87 of 96 sets became empty by twelve. Total correct was 9.38%, or 9/96 surviving fits. This is a test of irreversible collapse. A learner permitted to refit from scratch could recover. With only 12 initial demonstrations ten of 48 searches or expansions reached a cap, and nine fits ended empty. Final long mixed accuracy was 81.25% on that smaller panel. The result at 48 demonstrations cannot simply be extrapolated downwards.

### Sharing work without deleting hypotheses

For each satisfying class tuple retain the product of its member lists. These products are disjoint. On a new scene, partition each axis according to that operator's **whole reference maps at its actual uses**. Execute one representative per resulting cell and weight its answer by the cell's cardinality. After an answer, retain the compatible cells and merge rectangles differing on just one axis. Never merge based on a matching answer alone. This is exact for the supplied fixed operator channel and deterministic maps. If an operator's choice depends on the execution path, the partition needs a new proof.

| Operators | Initial dictionaries per fit | Scored scenes across fits | Explicit dictionary–scene pairs | Representative executions | Packed seconds | Fully batched seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 8 | 576 | 4,608 | 1,171 | 0.362 | 0.067 |
| 6 | 64 | 576 | 36,864 | 1,235 | 0.726 | 0.461 |
| 9 | 512 | 864 | 442,368 | 1,936 | 1.100 | 4.146 |
| 12 | 4,096 | 1,152 | 4,718,592 | 2,775 | 1.499 | 38.150 |

Counts are for all fitted populations at zero additional labels, once per scene. Timing is the sum over the first four populations per size on the same three test families. Packed time includes rebuilding the partitions. Full enumeration batches all scenes and runs dictionaries in blocks of 16. Every checked histogram of payload, final occurrence and history-correctness flag agreed across 720 scenes. An intermediate baseline splitting only by presence of an operator agreed wherever affordable, missing two scenes at the largest size because of its 512-cell cap. The packed method refused none. On small pools the graph construction overhead outweighed the saved executions. At 4,096 candidates the measured ratio was about 25 times. It is specific to this highly factorable family, hardware, batching and noise.

The training-time audit compared complete menu histograms, selected index and surviving program identities against enumeration on 1,279 rounds with at most 128 candidates. All passed. It did not exhaustively audit larger intermediate sets after every answer. At twelve operators, before observing responses there were 4,096 alternatives per fit even though the explicit expansion cap was 512. This is a hypothetical expansion overrun. The class search completed in all 16 fits. After up to 24 selected responses the mean remaining count was 2.19 and forced conflict accuracy 96.9%, versus 824 and 63.0% random. Correct unanimous answers covered 93.2% and 21.9% respectively. Do not turn the residual uncertainty into certainty. There are only six role permutations, reused above six operators. Products can still expand exponentially if many axes behave differently at once. This method is implemented in the experimental Rust search layer, without a production Knotrail format change.

### Stress test of the apparent speedup

The following three experiments were designed **after** the primary results. They change execution and verification only. The same 4,096 frozen assignments and four original timing seeds enter each test. All numerical comparisons are within this artificial family. No response changed the acquired dictionaries.

I gave every operator a conflicting input. In the first case the query could never reach those conflicts. In the second it could follow them until taking an exit, after which the other conflicts were unreachable. In the third all actor payloads were equal. Choosing either destination produced the same value but a different occurrence. For each new input I tested three ways to group programs.

* The original method compares operations as whole maps. A second compares them only at the union of possibly reachable references at each step, ignoring some repeated-use constraints in this scheduling calculation.
* The third runs one candidate from an unresolved product through the original graph and reads its entire trajectory. At each step split off the choices that would cause the first difference at that incoming reference. Each rejected product gets its own later execution. The remaining choices necessarily follow the representative by induction. No future execution inherits these equivalences.

| Twelve simultaneous conflicts | Distinct answers | Distinct histories | Whole maps | Reachable inputs | First divergence |
|---|---:|---:|---:|---:|---:|
| Unreachable | 1 | 1 | Over cap | 1 | 1 |
| One possible exit per step | 13 | 13 | Over cap | Over cap | 13 |
| Equal payloads | 1 | 4,096 | Over cap | Over cap | Over cap |

The last three columns count required executions where the 512-cell cap permitted completion. Across 132 stress and mixed scenes the methods refused 24, 16 and 8 respectively. Every completed method matched **each individual program's entire reference path**, final occurrence and payload. On the 48 mixed scenes with repeated operators, the three methods used 369, 74 and 69 representatives and took 556, 329 and 368 ms. The fewest executions did not give the fastest result. At twelve equal-payload conflicts the first-divergence approach spent 1.22 seconds trying and failing across four inputs, compared with about 11 ms to reject the product before execution. See [design and correction](FRONTIER.md) and [all cases](tables/frontier.csv).

**Failed first comparison.** I passed scenes of 12 and 16 events together to the explicit baseline. It built a graph for the first length and silently omitted the last four steps of the longer inputs. The first mismatch retained the same payload, final occurrence and history flag. Comparing the actual trajectories caught it. I discarded those results, preserved the failure in runs/frontier, separated the batches, and added assertions and a regression test. The checked build in runs/frontier-fixed refitted and rescored **all** 256 original joint specifications, reproducing all 31,008 scores outside timing. Original batches were homogeneous. The original snapshots still require this precondition.

### Keeping the past while sharing the future

There is a stronger form of sharing. Two programs can have different pasts and still require the same remaining computation. I added a temporary typed graph value in the separate [fold experiment](FOLD.md). One Knotrail operation per event reads the previous layer, the fixed instruction sequence and the existing learned action maps. Within a layer, alternatives can share the next step when they have the **same occurrence** and the **same remaining restrictions on rule choices**. Each incoming edge records its predecessor and the set of choices producing that transition. Every layer remains readable. Looking only at the final state would lose this evidence.

The key decision is when to stop carrying a constraint forward. If an operator occurs again, its earlier choice may constrain the next use. After its last use the constraint can leave the forward state. The old edge still records it. This is a supplied scheduling rule. It uses the future instruction sequence, so it assumes the full input is present. The algorithm has no licence to discard a restriction merely because the current value is unchanged.

**Why the count stays exact.** Start with one finite product of independent admissible action sets. At a given reference the outgoing choice sets partition the currently allowed choices for that operator. Multiply the prefix count by the fraction in each set. Every free choice on a live axis has the same number of completions inside this product. After a merge, the remaining domains match exactly, so adding counts preserves that invariant. The incoming choices stay disjoint by provenance. A particular original assignment selects one edge at every stage. These are counts of possible programs, not independent votes for an answer.

| Equal actors in every event | Different histories | Max states in one layer | Total states | Edges retaining choices | Bytes in layer values |
|---|---:|---:|---:|---:|---:|
| Use each operator once | 4,096 | 2 | 25 | 46 | 8,008 |
| Repeat each immediately | 4,096 | 2 | 49 | 70 | 15,688 |
| Use all twelve, then repeat them in order | 4,096 | 4,096 | 16,381 | 20,474 | 2,724,200 |

The last two cases contain the same operators, each used twice. **How long choices remain relevant** accounts for the difference. With delayed repeats, each earlier choice is needed later and the peak doubled with each additional conflicting operator. With immediate repeats it never exceeded two. These counts describe entries inside graph values. The first row used 317 Knotrail nodes including the underlying operation maps, the other rows 617. Byte counts cover the stored layer values and vector capacities. They exclude observation storage, model data, other graph nodes and scratch space.

At 512 states per layer, preserving every past constraint in the forward key refused 24 of 188 scenes. Releasing at last use refused eight. At a limit of 4,096 the latter completed every scene. Every one of the **770,048 program–scene pairs** had a unique matching route through the recorded edges, verified at every step against explicit execution. Every intermediate multiplicity also matched. Both passes agreed. A limit on states per layer and a limit on complete trajectories are different budgets.

With the larger cap, constructing and executing these shared graphs took 0.977 seconds in total, then explicit identity and multiplicity checks took 0.184 seconds given the reference results. The explicit batched runner took 65.80 seconds to generate those reference results. Repeated times were 0.968, 0.167 and 62.90 seconds. Peak RSS for the first combined process was 111.9 MiB. The explicit path constructs per-program output vectors. The shared path returns a graph that the verifier traverses using program identities. Timings exclude file parsing, product expansion and unrelated audit overhead. These implementations produce different forms of output, so these measurements do not give an intrinsic speed ratio for arbitrary workloads. [All measurements](tables/fold.csv) include resource refusals.

### A later edit changes what an earlier step must retain

I replaced the operator at position two, six or twelve by the first operator. An internal Knotrail probe changed the cue map. A separately rebuilt input changed the corresponding observation. I checked every layer against cold execution and every program against the actual reference trajectory of the explicit graph. For each family and seed a fourth probe changed an unselected operation map as a negative control.

On the equal-payload cases, changing the sixth instruction altered **9,216 of 16,384 histories** across four seeds. All final answers and final references stayed fixed. The number of distinct histories per scene fell from 4,096 to 2,048 because a choice now had to recur. The first graph layer retained that choice again, before any observed path differed. On the exit cases, the same edit changed 320 histories and 256 payloads. On unreachable conflicts it changed no history. None of twelve unused-map interventions changed a witness. All 48 probes restored all 13 layer values and their provenance, including the initial state. The cue probes ran 12 operations on a 317-node graph. This is an operation count, not a matched timing comparison. See [protocol](REVISIT.md) and [records](tables/revisit.csv).

This result is the strongest case here for an architectural primitive. It requires access to the complete instruction order, a deterministic single-reference state and a known finite product. It does not apply directly to self-modifying control, hidden dependencies or open-ended streams. A dynamic change to a future use must invalidate the earlier decision to release its constraint. The experiment makes that dependency explicit and pays for it with edges to future cues.

### Replication on the remaining dictionaries

After these tests I froze a separate [replication protocol](EXTENDED.md) covering all twelve remaining dictionaries in this series. I increased only the explicit audit allowance in copies of their tickets, from zero to 4,096, and verified that every other byte stayed unchanged. I reran in reverse measurement order on the older dependency. All 1,692 layer records and 144 probe records matched outside clocks.

* Every additional dictionary needed at most two simultaneous states in the full adjacent-repeat case and 4,096 in the delayed-repeat case. With the wide allowance all 2,310,144 additional program–scene comparisons passed. At 512 states, the last-use rule still refused 24 of 564 scenes. Carrying all restrictions refused 72.
* With the sixth-instruction edit in the equal-payload case, 31,744 of 49,152 additional histories changed while no final occurrence or payload did. All 1,872 layer restorations passed. The combined two panels checked 3,080,192 program–scene pairs and 192 interventions on 16 fitted dictionaries. These are repeated measurements within programs. They are not millions of independent tasks. [Replication output](runs/extended/execute.log).
* To check the state update outside the learned grammar, I tested every three-step schedule over two binary choices with arbitrary total maps on two addresses, including all 32,768 combinations of schedules and maps. I also sampled 10,000 schedules with varying numbers of alternatives. Comparing the stored route and count against direct lookup for each assignment gave 786,432 exhaustive and 5,200,382 sampled step checks with no disagreement under either retention rule. This last check tests the Rust operation in isolation, without graph scheduling or fitting. [Test code](runs/layer-property/src/graph/layers/differential.rs) and [results](runs/layer-property/tests.log).
