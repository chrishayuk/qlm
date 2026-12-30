# 1. What to reopen and when to grow

## Representation and limits

The unit of learning is a partial occurrence map. The graph never substitutes an interchangeable symbol id for the occurrence it came from. A useful path may lead to any intermediate position. At inference the graph reads from those positions, composes maps, evaluates conditional transitions, writes the selected occurrence and only resolves a payload to score it. Missing is a real result. Vector lanes provide scope. The model data are short path strings, guard trees and later programs referring to them. Under the hood each evaluation commits an ordered graph to a fresh Knotrail store and uses its pinned compute session. The engine's production executor is outside this labelled research spike. [Design](../DESIGN.md) gives the five architectural answers, ownership and removal criterion.

In a flat stream with unidentified ordered records, a hidden matching law specifies which conflicting earlier record is current. Symbols are random and remapped. The learner is given an anchor, adjacency, earlier and later equal-token links, and labelled terminal values. It sees no record boundaries, role names, true path or answer position. The unconditional law requires matching one symbol. The other five laws also depend on first, both, either, first without second or exclusive-or matches. Each of 80 independently permuted layouts has all six laws. Results on the six laws share the same layout and cannot be treated as independent replicates.

## REOPEN-001

Keep all consistent paths through six steps on the twelve old observations. They were not used at prediction time after the first commitment. When more evidence arrives, filter those paths, require exact equality to exhaustive recomputation, and then choose the cheapest surviving explanation. This tests reopening from a retained archive. No deleted bit of knowledge is reconstructed out of nothing.

On the unconditional law with 32 additional ambiguous labels, 51 of 80 initially selected paths were contradicted. Every one was recoverable from the archive. Keeping only the best length tier rescued 13. One-edit neighbourhoods of the first winner rescued none. Across all 3,840 new iid tests, the frozen first winner got 1,623, the minimum tier 2,016 and the full archive 3,840. Refit from scratch and fitting only the 32 new labels also got 3,840. New-only fitting could damage earlier observations at small budgets. At one update it retained 845 of 960 old responses. Archive filtering and full refit retained all 960.

The archive stored 19–67 paths, averaging 38.44 and 328 compact JSON bytes per layout. Across these 80 updates it checked 3,075 paths and 38,407 case visits against 436,880 and 510,684 for refit. Measured filtering took 1.01 ms versus 93.74 ms for fresh enumeration. These figures exclude setting up the observed graph maps. Adding setup changes the comparison to 146.08 versus 252.95 ms. Initial acquisition including setup cost 179.89 ms across layouts. End-to-end savings are far smaller than the search-only ratio. Every ordered survivor list matched exhaustive recomputation across 5,760 paired prefix conditions.

## DISCOVER-001

When no straight path survived, the learner could form one bounded guarded back-edge. Reachability over executed maps proposes entry, movement and return paths. A stopping tree is learned by intersecting possible stopping positions with the visited positions carrying each answer label. Duplicates create latent credit ambiguity. The first-witness arm pretends the first label occurrence along a proposed walk must have been the right stop. The alternative retains a bit set of possible stops and checks whether the first stop selected by the candidate tree belongs to that set. Both require exact fit and use the same supplied graph language. The structural search limits and lossy pruning assumptions are in the [protocol](../REVISION.md).

| Training feedback after the first 12 cases | Long exact answers, out of 23,040 | Perfect layouts and laws, out of 480 |
|---|---:|---:|
| 1 | 4,284 | 82 |
| 2 | 5,727 | 108 |
| 4 | 9,399 | 181 |
| 8 | 15,108 | 308 |
| 16 | 20,517 | 426 |
| 32 | 22,512 | 469 |

These updates draw repeated output symbols from three possibilities. At 32 updates, explanatory alternatives beat first-witness credit by 81.04 percentage points, approximate paired 95% interval 78.11 to 83.98 points. Both first-witness budgets only solved the unconditional task, 3,840 of 23,040. Raising the guard budget tenfold increased their checks to 517,963,762 with zero additional held-out successes. With unique training values both approaches reached 23,040. Thus the evidence favours retaining ambiguous endpoints when labels collide. It does not establish a universal advantage of deeper search.

| Same ambiguous training, 32 updates | Correct on longer streams |
|---|---:|
| Full archive only | 3,840 |
| Single predicate level | 7,680 |
| Random order, 2,048 proposal cap | 10,176 |
| Size order, same cap | 21,072 |
| All possible stops, full budget | 22,512 |

The matched cap gave a 47.29-point advantage for size order, approximate paired interval 39.48 to 55.11. The two arms actually screened 796,986 versus 813,112 skeletons, visited 12.57 versus 2.27 million positions and took 3.21 versus 3.03 seconds of search. Equal cap is not equal work. Full search examined 47.68 million skeletons and 131.40 million positions, 6.29 s exclusive of basis, checking and all other arms. Seventeen searches hit a limit. Eleven returned no model, accounting for all 528 misses. Six had provisional solutions. No assertion that unsuccessful programs are mathematically impossible. All 469 deployed winners fit 44/44 training cases. Their mean standalone JSON length was 104 bytes, maximum 150, excluding the common interpreter, bound, alternative archive and search trace.

## What the answers conceal

At 32 ambiguous updates, the exact output reference matched the label on 22,512 long cases. Only 3,744 had the generator's strict pivot trace. Discounting a leading visit to the final three query positions increased that to 13,200. A straight path cannot have a loop trace, and symmetric predicates can support an equivalent traversal using another pivot. This is diagnostic disagreement, not proof every alternative path is wrong. Identical accuracy persisted on fresh ordinary cases, changed gaps, reordered records and paired value collisions. When fields were relocated, only 2,142 of 23,040 were right, or 9.30%. The model is tied to a schema. On absent matches all 23,040 refused, including the 528 missing models. The 25-group test gave 7,889 positives. Group count is not a count of required loop visits.

At the selected loop node, 9,336 directed changes returned the prescribed earlier occurrence and 9,336 control lanes stayed fixed. Removing the selected reference produced zero in every edited output lane. The 778 probes ran one downstream node each and restored both value and provenance. Replacing the decisive symbol in the observed input instead changed every available prediction. It yielded the earlier exact reference on 22,504 of 22,512. All 22,512 shams were invariant. Those two input edits ran 99,190 graph nodes across the panel. The order-of-magnitude difference is about invalidation location. A late edit does not price an input change.

A [cold follow-up](../AUDIT.md) held every program fixed. All eight missing earlier references in each treatment reappeared at 64 visits. That also recovered every available program on the beyond-bound population. Repeated-value runs used 127,864 total nodes instead of 50,064 and 7.36 versus 3.27 seconds for cold edited execution. These supplemental rescored results do not replace primary scores.

Sources include [scores](../tables/revision/scores.csv), [paired estimates](../tables/revision/paired.csv), [work](../tables/revision/cost.csv), [archive diagnostics](../tables/revision/diagnostics.json), and [rescoring](../runs/audit2/d1.model).
