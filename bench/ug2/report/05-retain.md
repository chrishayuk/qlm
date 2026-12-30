# 5. What can the graph safely forget?

## SHARE-001

The original result on 4,096 histories assumed a known continuation. Here a freshly learned program decides which competing record to read. Twelve uncertain occurrences each admit two symbols, producing the same number of alternatives. A history is still addressable by its 12 choices. The question is how often the graph can reuse a particular result. The number of representative evaluations is a different quantity from the number of graph states or the bytes required to store the histories.

In 24 paired seeds times six laws, all 144 programs fit their 52 labelled observations. One training ambiguity set then provides the learner with 64 complete random histories. From each, flip one choice at a time and measure whether the answer reference changes. Rank choices by this impact. A passive policy instead uses associations with the output of 832 independent histories, matching the 64 × 13 active evaluations. Freeze priorities before testing a fresh ambiguity set. No teacher answers are used to rank.

A separate, supplied rule checks whether the exact computation at a representative can be reused. It fixes variable positions needed along the realised path, including any that might introduce a nearer match. The other values may vary independently within their stated two-value domains. If a required bit is still free, split on one such bit and run the opposite child. Induction over the actual graph dependencies establishes invariance for the named output. Ranking affects the work required. It cannot authorise deletion.

| Schedule on ordinary held-out histories | Lanes evaluated | Incorrect references | Execution with checks |
|---|---:|---:|---:|
| Unshared | 589,824 | 0 | 24.93 s |
| Certified, physically first | 51,393 | 0 | 5.91 s |
| Certified, random | 32,592 | 0 | 4.74 s |
| Certified, flip impact | 25,440 | 0 | 4.71 s |
| Certified, passive associations | 23,020 | 0 | 4.11 s |
| Certified, physically last | 21,474 | 0 | 3.96 s |
| Trust the observed impact mask alone | 397,696 | 125 | 21.08 s |

The exhaustive run supplies the reference answer of each frozen program. These are execution parity results, independent of whether the program learned the hidden law. The active policy reduced lanes by 23.2× and wall time by 5.3×. Learning the ranking itself cost 5.60 s active or 4.70 s passive across these worlds. Both costs exclude the common 2.74 s to acquire the programs. On remapped choices the active order used 31,283 lanes and the passive one 32,920. The difference is too dependent on the layout to recommend a general intervention advantage. Under this remapping, trusting the empirical mask alone lost **95,160** references. A rare dependence can be completely invisible in the sample.

## SHARE-002

A certificate for the latest read cannot justify discarding the alternative histories. In new worlds under the same 144 programs we requested all four prefix versions. Later records were made inert in place to preserve positions, so the experiment concerns eligibility at a fixed layout. Each version has its own read certificate. All four partitions can refer back to the same 12-bit assignment. For example, two groups fixing disjoint sets of choices have a nonempty intersection. When both fix the same choice, they are compatible only if they agree. This allows a later read to refine the previous grouping without rewriting the earlier answer.

* Keeping just the newest representative corrupted 375,593/1,769,472 earlier reference requests, **21.23%**. When the output symbols of the new records were tied, only 280,408 payload errors were visible. Starting with the oldest and collapsing first corrupted 928,632 later references.
* Keeping separate certified partitions used 37,809 graph lanes for 2,359,296 versioned history requests. All agreed with exhaustive execution. Timings were 22.18 s versus 219.45 s on the ordinary set. A materialised intersection would have had 62,943 groups. There were 2,304 distinct answer tuples summed across worlds. Neither figure measures the memory of the actual representation.
* The original domains and assignments are indispensable. The experiment protects only the reads actually certified for these alternatives. It provides no general rule for proving that a past observation can never matter again.

[Sharing design](../SHARE.md) · [Training and probes](../tables/share/train.csv) · [Orders and costs](../tables/share/scores.csv) · [Historical design](../HISTORY.md) · [Collapse losses](../tables/history/loss.csv) · [Product partitions](../tables/history/product.csv)

## REOPEN-002

Can the same alternatives survive genuine change and noisy observations? On each of 96 stream seeds, 12 initial labels created an archive of paths, followed by 16 unlabelled calibration rows and 96 updates. The learner got no change flags. At each saved snapshot we later asked four fresh distinguishing questions. A switch starts at a random time and reverses later. Noisy streams flip the intended label with probability 0.15, sometimes invisibly. The reported score is correct occurrence out of 36,864 requests per regime, pooled over streams. No test probe updated the model.

| Policy | Stable | Stable, noisy | Switch | Switch, noisy | Sustained corruption |
|---|---:|---:|---:|---:|---:|
| Strict deletion | 99.83% | 8.34% | 31.10% | 8.19% | 31.45% |
| Restart on contradiction | 99.83% | 84.24% | 99.15% | 83.75% | 63.51% |
| Cumulative loss | 99.83% | 99.35% | 64.34% | 63.78% | 85.56% |
| Last eight observations | 99.83% | 96.91% | 92.47% | 89.81% | 63.53% |
| Fixed switching rate | 99.80% | 96.17% | 96.33% | 91.41% | 63.42% |
| Mixture of rates | 99.88% | 98.40% | 97.72% | 87.96% | 64.74% |

Fixed share redistributes 1/16 of the mass and uses 0.9 and 0.1 as multiplicative match and mismatch factors. The adaptive policy mixes 16 supplied noise and switching settings and preserves every archived hypothesis. On noisy switches the latter gained 24.18 points over cumulative loss, paired approximate 95% interval 22.33 to 26.04. It trailed the small window by 1.85 points and fixed share by 3.44. The more elaborate policy did not win the primary comparison. A switch estimate is a modelling choice. The weighting factors are heuristic.

In the last column the law stays put while the labels describe a different law for a sustained interval. The complete evidence stream is identical to the clean switch column. All methods made exactly the same commitments within each pair. In the changed interval the mixture had 12,776 correct references in the switch world and only 620 in its corruption twin, across 13,396 pairs. The two distinct references are mutually exclusive. No policy seeing only those observations can do better than half when both worlds are equally weighted in that interval. A saved pre-switch model got all 13,396 old-law probes right in that condition. Choosing the correct snapshot would itself require evidence. The evaluator knew the boundary.

[Stream design](../DRIFT.md) · [Every policy, uncertainty and retention](../tables/drift/scores.csv)
