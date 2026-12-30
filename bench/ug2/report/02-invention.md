# 2. Can a computational relationship become a reusable operation?

## Withdrawing the same-symbol links

[DISCOVER-002](../DISCOVER.md) begins with only left and right motion plus the ability to construct a loop. The constructor takes a step of one or two in either direction, compares two tokens at signed offsets of at most one from the moving and starting references and stops on equality or inequality. That gives 72 possible loops. The learner is given a large hint about useful computations. It must decide which loops and paths to use from terminal symbols only. The candidate is data, never a dedicated implementation of a hidden lookup rule.

Each of 64 seeds supplies four eight-example source tasks. Each task requires one hidden link and an output displacement. The source curriculum deliberately covers both directions. The observations have opaque symbols, repeated occurrences on both sides and a supplied starting handle. A separate downstream task has up to four successive links in a permuted spatial order. No source program has solved that composition. Target acquisition still gets labelled examples. A proposal may move, apply a loop and use its output as the next input. Every map is executed on Knotrail. Search uses the vectors of resulting references and retains one low-cost program per training vector. Thus two programs which agree on the training rows can still be confused. Every selected program is compiled back to the same graph and checked against the evidence.

The main intervention on the model occurs *between* tasks. Keep the union of loops used by the four fitted programs. Remove one loop, starting with the most expensive. Refit every earlier task on the reduced vocabulary. Commit the removal only when every original task still fits. Repeat and verify the final source fits. This is greedy deletion with replay. A term is reusable because it is a callable reference transformation. The earlier task programs are revised. No old answer has to be stored in the downstream program.

## Results

All 64 source libraries ended with the same two loops alongside L and R. One steps left until the cursor token equals the starting token. The other steps right under the same condition. Each starts one position away and returns the first hit. Missing at a boundary or after 96 visits is an explicit outcome. Independent assessment against a direct enumerator found 7,697/7,697 matching positional effects for each intended direction on all 1,155 canonical equality patterns of lengths 1 through 7. Repeated runs recovered identical code, so there are only 7,697 different position tests per direction. The short-sequence check does not cover the horizon limit.

| Four links, 16 labels, longer gaps | Correct references out of 2,048 | Exact paths | Perfect layouts out of 64 |
|---|---:|---:|---:|
| Adjacency only | 0 | 0 | 0 |
| Random pair of loops | 0 | 0 | 0 |
| Two cheapest loops with random ties | 416 | 416 | 13 |
| Only the first source task | 32 | 32 | 1 |
| All loops from scratch | 224 | 0 | 7 |
| Scratch, unit instruction cost | 480 | 0 | 15 |
| Scratch, 20× proposal budget | 1,984 | 0 | 62 |
| Unpruned source union | 2,048 | 128 | 64 |
| Unit-cost source union | 2,048 | 32 | 64 |
| Pruned library | 2,048 | 2,048 | 64 |

The pruned minus scratch difference was 89.06 percentage points, paired approximate 95% interval 81.20 to 96.93 across seeds. The larger scratch budget reduced the endpoint gap to 3.13 points. Most of this difference at equal budget is an acquisition-efficiency effect. Where the controls found a program, they often got all the answers. Search failure counts against the method. The reference-path metric counts extra scans as departures from the generator, even when they implement the right endpoint.

| Target labels | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Correct long answers out of 2,048 | 136 | 253 | 1,845 | 2,016 | 2,048 |
| Exact complete paths | 0 | 64 | 1,824 | 2,016 | 2,048 |

The source cost is 32 labels, not free prior knowledge. All 8,192 fresh long source cases remained correct after pruning and had exact paths. The source union originally had extra variants that shifted the comparison. Training with unit instruction costs could even prefer a contrived comparison loop to two ordinary moves. A high score under that objective can be obtained without the desired representation.

The pruned four-link programs also hit 2,048/2,048 on each ordinary, touching, wider-block and repeated-filler condition. When the distance between records exceeded the bound they refused all 2,048. The model cannot extrapolate arbitrarily far by virtue of containing a loop. During long tests, 256 internal probes removed a nonterminal scan result. All 4,096 edited live outputs disappeared, 4,096 other lanes held their exact references, and restoration checks passed. The probes ran 1,333 graph nodes in total. Such removals establish use of an intermediate. They alone cannot identify a correct algorithm.

## A counterexample to answer equivalence

The [frozen perturbation study](../ALIAS.md) asks whether strict path mismatch has observable consequences. The stipulated extension is nearest equal in the latent direction followed by the latent displacement, with absence propagated. It agrees with the original generator on all 2,048 new unmodified cases. The original data do not uniquely require it. Each pruned four-link expression met a sufficient syntactic criterion for that extension. At each stage it performs the specified unit search, then the specified signed moves. Induction over those stages gives identical reference output or absence on arbitrary rows under the same bounds. The proof applies to these programs and this specification only.

| Held-out perturbation | Pruned exact | Unpruned exact | Larger scratch budget |
|---|---:|---:|---:|
| Original new cases | 2,048 | 2,048 | 1,984 |
| Introduce a matching neighbour at the final origin | 2,048 | 1,248 | 1,824 |
| Unify first and final link symbols | 2,048 | 2,048 | 1,984 |
| Replace input by draws from six symbols | 2,048 | 1,521 | 1,522 |

The neighbour edit changes the specified result every time. Of the 1,838 cases whose new answer exists, the pruned library got all and the union got 1,038. On random six-symbol rows, 1,597 unpruned payloads looked right while only 1,521 references were right, counting valid absence in both. The contrasting unification row is important. Plenty of interventions would have failed to expose the shortcut. These probes demonstrate a concrete, avoidable generalisation loss under a supplied interpretation of the extended problem.

## Cost and interpretation

The 64 four-link runs after transfer used 41,702 extension attempts versus 756,278 from scratch and 3,130,676 under the enlarged budget. Search-only totals were 7.8 ms, 154.5 ms and 1.00 s. Compiling the 16-example index at four links took 0.86 s for the reduced library and 27.81 s for all candidates. In contrast, all 256 source index builds together took 94.73 s, with another 6.24 s including deletion and replay. The study pays for several comparative arms on the same data. A single new task would not amortise that source investment. The smaller target index had 582 graph nodes versus 20,843 across the full graph batches. The final four-link programs used 583 nodes each on average because 96 visits were actually unrolled. The operation names are local indices and require the accompanying code definitions.

See [sample counts and scores](../tables/invent/scores.csv), [work](../tables/invent/cost.csv), [index costs](../tables/invent/index.csv), [paired comparisons](../tables/invent/paired.csv), [dictionary identities](../tables/invent/library.csv), [finite checks](../tables/invent/primitives.csv), and [new counterexamples](../tables/alias/perturb.csv). NOVELTY-001 below asks how much of this success survives removing all source labels.

### Inspect a failed prediction

Take the first case of seed 410002, starting at occurrence 59. Both models returned occurrence 46. Make the symbol at position 70 identical to the one at 71. Position 71 is the final search origin. The nearest earlier occurrence changes from 44 to 70. Two steps right now lead to 72.

| Frozen graph | Before | After | Why |
|---|---:|---:|---|
| Pruned | 46 | 72 | Tests the position just reached, then moves right twice |
| Unpruned | 46 | 46 | Steps left and tests one place further left. The first comparison is at 69, skipping 70. It stops at 45 on evidence from 44, then moves right once |

[Raw graph traces](../runs/witness/case.model) contain this case and two preceding controls. The traces are one-based positions, with 0 denoting absence. They are measured by executing prefixes of the actual programs on the same input. This worked example was selected to explain a failure. The full perturbation table above estimates how often it occurs.

<!--TRACE-->
