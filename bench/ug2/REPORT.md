# Can QLM learn which computation to run?

**Universal Graph Research · 27 December 2026 · Second two-hour window**

## Executive summary

**Yes, within a supplied language of graph edits.** Earlier experience can change an executable operation, and that change can determine a later answer even when every target training example supports two incompatible readings. The clearest advance is a test that isolates that transfer. The strongest warning is how easy it was to make a useful intermediate look dispensable.

| Question | Decisive observation | Interpretation |
|---|---|---|
| Did source experience matter? | In paired worlds with identical target training, matched libraries scored 1,536/1,536. Swapped libraries scored 42. The best score available without distinguishing evidence was 789. | Source labels selected a computation that mattered. The experimenter associated each target with its source. |
| Could a cheap prior explain the earlier success? | On a simpler population, selecting diverse maps on unrelated symbol strings recovered the same library on 40/40 seeds. | A perfect transfer result alone does not show that source supervision was necessary. |
| Can the learner change its representation? | Separating the starting reference from the comparison key solved all 1,536 derived-key tests. A fixed movement-only key solved none. | The connections were learned. The option of splitting a connection was supplied. |
| Can it grow an operation? | On displaced handles, credit from both ends recovered 1,488/1,536 long answers. Credit from the answer alone got 48. | An edit can earn credit before its output is the answer. |
| Is that credit enough? | Under label collisions, pruning left 64/1,280 correct. Keeping the full vocabulary and checking a common continuation recovered 1,280. | Use an approximate score to order work. Require stronger evidence to discard it. |
| Does this work on prose? | Real continuations produced useful recurrence paths, yet the induced tree got 1,252 later Austen words against 4,078 for a trigram. | There is evidence of local repetition learning. The language-model gap remains large. |

**Recommendation.** Make a retained explanation a graph object with its own dependencies, observation scope and possible continuations. Test the intersection of these possibilities before committing. Allow reopening after new evidence. A certificate that two histories give the same answer now must expire when the query or version changes. The best immediate engineering candidate is a measured 21–22× reduction in the cost of constructing deterministic lookup tables, restricted to cases where intermediate visits need no separate intervention.

**Assessment.** This run yielded an optimisation, a bounded acquisition method and reusable learned address transformations. No system here discovered its own edit language, decided which source domain to trust without a cue, or learned open-ended natural-language semantics. There is no evidence for a universal learning algorithm yet. The most promising common mechanism is to retain the specific ways an intermediate could still contribute to an answer, then eliminate only those that contradict evidence under the current assumptions.

All work stayed in an isolated Rust research tree on frozen QLM and Knotrail sources. No agents were spawned, no production model was trained or changed, and nothing was submitted for release. [Reproduction guide](README.md) · [Design](DESIGN.md) · [Prior studies](report/PRIOR.md) · [Run ledger](report/LEDGER.md) · [Measurement receipts](tables/verified.csv)

## How to read the evidence

An **occurrence** is a specific position, even when another position holds the same symbol. A reference is a handle to that position. A program is a sequence or graph of operations that consumes references and returns other references, with missing as a possible value. A correct payload can hide a wrong reference. A correct reference can hide a fragile procedure. We therefore measured answers, exact references, selected intermediate positions and responses to interventions separately.

Synthetic data were generated independently for each declared split using deterministic seeds. All scores include missing programs unless a conditional denominator is explicitly given. Development populations determined settings. The confirmatory specifications and binaries were frozen before evaluation. Follow-up studies reuse some frozen models to ask new questions. They are identified separately from fresh acquisitions. Intervals quoted below are descriptive paired estimates across the indicated unit. Neither thousands of related rows nor several reuses of the same book constitute thousands of independent discoveries.

The protocols build on earlier QLM graph-native acquisition and composition work and the LARQL GRAPH, CONVERGE, CRACK and FORMAT findings. In particular, behaviour and mechanism can disagree. The new questions concern restoring a refuted explanation, growing the representation when restoration fails, preserving a future read, and using feedback available without an external oracle.

# 1. What to reopen and when to grow

## Representation and limits

The unit of learning is a partial occurrence map. The graph never substitutes an interchangeable symbol id for the occurrence it came from. A useful path may lead to any intermediate position. At inference the graph reads from those positions, composes maps, evaluates conditional transitions, writes the selected occurrence and only resolves a payload to score it. Missing is a real result. Vector lanes provide scope. The model data are short path strings, guard trees and later programs referring to them. Under the hood each evaluation commits an ordered graph to a fresh Knotrail store and uses its pinned compute session. The engine's production executor is outside this labelled research spike. [Design](DESIGN.md) gives the five architectural answers, ownership and removal criterion.

In a flat stream with unidentified ordered records, a hidden matching law specifies which conflicting earlier record is current. Symbols are random and remapped. The learner is given an anchor, adjacency, earlier and later equal-token links, and labelled terminal values. It sees no record boundaries, role names, true path or answer position. The unconditional law requires matching one symbol. The other five laws also depend on first, both, either, first without second or exclusive-or matches. Each of 80 independently permuted layouts has all six laws. Results on the six laws share the same layout and cannot be treated as independent replicates.

## REOPEN-001

Keep all consistent paths through six steps on the twelve old observations. They were not used at prediction time after the first commitment. When more evidence arrives, filter those paths, require exact equality to exhaustive recomputation, and then choose the cheapest surviving explanation. This tests reopening from a retained archive. No deleted bit of knowledge is reconstructed out of nothing.

On the unconditional law with 32 additional ambiguous labels, 51 of 80 initially selected paths were contradicted. Every one was recoverable from the archive. Keeping only the best length tier rescued 13. One-edit neighbourhoods of the first winner rescued none. Across all 3,840 new iid tests, the frozen first winner got 1,623, the minimum tier 2,016 and the full archive 3,840. Refit from scratch and fitting only the 32 new labels also got 3,840. New-only fitting could damage earlier observations at small budgets. At one update it retained 845 of 960 old responses. Archive filtering and full refit retained all 960.

The archive stored 19–67 paths, averaging 38.44 and 328 compact JSON bytes per layout. Across these 80 updates it checked 3,075 paths and 38,407 case visits against 436,880 and 510,684 for refit. Measured filtering took 1.01 ms versus 93.74 ms for fresh enumeration. These figures exclude setting up the observed graph maps. Adding setup changes the comparison to 146.08 versus 252.95 ms. Initial acquisition including setup cost 179.89 ms across layouts. End-to-end savings are far smaller than the search-only ratio. Every ordered survivor list matched exhaustive recomputation across 5,760 paired prefix conditions.

## DISCOVER-001

When no straight path survived, the learner could form one bounded guarded back-edge. Reachability over executed maps proposes entry, movement and return paths. A stopping tree is learned by intersecting possible stopping positions with the visited positions carrying each answer label. Duplicates create latent credit ambiguity. The first-witness arm pretends the first label occurrence along a proposed walk must have been the right stop. The alternative retains a bit set of possible stops and checks whether the first stop selected by the candidate tree belongs to that set. Both require exact fit and use the same supplied graph language. The structural search limits and lossy pruning assumptions are in the [protocol](REVISION.md).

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

A [cold follow-up](AUDIT.md) held every program fixed. All eight missing earlier references in each treatment reappeared at 64 visits. That also recovered every available program on the beyond-bound population. Repeated-value runs used 127,864 total nodes instead of 50,064 and 7.36 versus 3.27 seconds for cold edited execution. These supplemental rescored results do not replace primary scores.

Sources include [scores](tables/revision/scores.csv), [paired estimates](tables/revision/paired.csv), [work](tables/revision/cost.csv), [archive diagnostics](tables/revision/diagnostics.json), and [rescoring](runs/audit2/d1.model).

# 2. Can a computational relationship become a reusable operation?

## Withdrawing the same-symbol links

[DISCOVER-002](DISCOVER.md) begins with only left and right motion plus the ability to construct a loop. The constructor takes a step of one or two in either direction, compares two tokens at signed offsets of at most one from the moving and starting references and stops on equality or inequality. That gives 72 possible loops. The learner is given a large hint about useful computations. It must decide which loops and paths to use from terminal symbols only. The candidate is data, never a dedicated implementation of a hidden lookup rule.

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

The [frozen perturbation study](ALIAS.md) asks whether strict path mismatch has observable consequences. The stipulated extension is nearest equal in the latent direction followed by the latent displacement, with absence propagated. It agrees with the original generator on all 2,048 new unmodified cases. The original data do not uniquely require it. Each pruned four-link expression met a sufficient syntactic criterion for that extension. At each stage it performs the specified unit search, then the specified signed moves. Induction over those stages gives identical reference output or absence on arbitrary rows under the same bounds. The proof applies to these programs and this specification only.

| Held-out perturbation | Pruned exact | Unpruned exact | Larger scratch budget |
|---|---:|---:|---:|
| Original new cases | 2,048 | 2,048 | 1,984 |
| Introduce a matching neighbour at the final origin | 2,048 | 1,248 | 1,824 |
| Unify first and final link symbols | 2,048 | 2,048 | 1,984 |
| Replace input by draws from six symbols | 2,048 | 1,521 | 1,522 |

The neighbour edit changes the specified result every time. Of the 1,838 cases whose new answer exists, the pruned library got all and the union got 1,038. On random six-symbol rows, 1,597 unpruned payloads looked right while only 1,521 references were right, counting valid absence in both. The contrasting unification row is important. Plenty of interventions would have failed to expose the shortcut. These probes demonstrate a concrete, avoidable generalisation loss under a supplied interpretation of the extended problem.

## Cost and interpretation

The 64 four-link runs after transfer used 41,702 extension attempts versus 756,278 from scratch and 3,130,676 under the enlarged budget. Search-only totals were 7.8 ms, 154.5 ms and 1.00 s. Compiling the 16-example index at four links took 0.86 s for the reduced library and 27.81 s for all candidates. In contrast, all 256 source index builds together took 94.73 s, with another 6.24 s including deletion and replay. The study pays for several comparative arms on the same data. A single new task would not amortise that source investment. The smaller target index had 582 graph nodes versus 20,843 across the full graph batches. The final four-link programs used 583 nodes each on average because 96 visits were actually unrolled. The operation names are local indices and require the accompanying code definitions.

See [sample counts and scores](tables/invent/scores.csv), [work](tables/invent/cost.csv), [index costs](tables/invent/index.csv), [paired comparisons](tables/invent/paired.csv), [dictionary identities](tables/invent/library.csv), [finite checks](tables/invent/primitives.csv), and [new counterexamples](tables/alias/perturb.csv). NOVELTY-001 below asks how much of this success survives removing all source labels.

### Inspect a failed prediction

Take the first case of seed 410002, starting at occurrence 59. Both models returned occurrence 46. Make the symbol at position 70 identical to the one at 71. Position 71 is the final search origin. The nearest earlier occurrence changes from 44 to 70. Two steps right now lead to 72.

| Frozen graph | Before | After | Why |
|---|---:|---:|---|
| Pruned | 46 | 72 | Tests the position just reached, then moves right twice |
| Unpruned | 46 | 46 | Steps left and tests one place further left. The first comparison is at 69, skipping 70. It stops at 45 on evidence from 44, then moves right once |

[Raw graph traces](runs/witness/case.model) contain this case and two preceding controls. The traces are one-based positions, with 0 denoting absence. They are measured by executing prefixes of the actual programs on the same input. This worked example was selected to explain a failure. The full perturbation table above estimates how often it occurs.



# 3. Did the source labels actually teach the rule?

## NOVELTY-001

The two operations retained in Chapter 2 are exceptionally cheap under the supplied grammar. On sparse observations the cheapest inequality loops often behave exactly like plain movement. Rejecting redundant maps might leave just the useful pair without any labelled source experience. To test that explanation, we used 40 fresh layouts, retained the two-slot budget and changed what was available to the dictionary selector. The downstream learner still got 16 labelled examples. No prior evaluation answer was used in selecting a dictionary.

| Source policy | Recovered the same pair, out of 40 | Correct longer four-link references, out of 1,280 |
|---|---:|---:|
| Labelled source tasks, deletion with replay | 40 | 1,280 |
| Choose two cheapest, random ties | 6 | 192 |
| Keep all four cheapest | Larger vocabulary | 1,280 |
| Remove duplicate effects on sparse observations, no labels | 40 | 1,280 |
| Same filter on all positions with repeated filler | 6 | 192 |
| Maximise map diversity on unrelated random sequences | 40 | 1,280 |
| Same diversity test when every symbol is doubled | 0 | 0 |
| Labelled source tasks with repeated filler | 40 | 1,280 |

All six cheap pairs were evaluated separately. Only one transferred perfectly. On sparse inputs a modest prior reliably finds it. Even unrelated eight-symbol streams sufficed with a farthest-first rule measuring Hamming distances to retained maps, absence and identity. In the doubled condition the map statistics changed enough to undo this effect. Computationally, filtering had to access the candidate maps. There was no reduction in the charged full compilation budget.

**The earlier success cannot establish a need for supervised source learning.** The language, cheap operations, two-slot choice, layouts and downstream supervision already explain a great deal. This negative result motivates an information test.

[Design](NOVELTY.md) · [Selected identities](tables/novel/match.csv) · [Transfer](tables/novel/scores.csv)

## TWINS-001

Construct two explanations for the same stream. One accepts the nearest equal symbol in the given direction. The other accepts the nearest such symbol an even number of positions away. Each movement is followed by a learned shift to a neighbour on the four-link target. The distributions include a nearer opposite-parity rival with probability 0.55 per opportunity. Both trajectories are built into the same stream. The learner gets neither parity annotations nor the sought direction. Each pair uses exactly the same visible input and starting positions. Only the observed terminal labels can distinguish the meanings.

Each source library is learned separately from four tasks of twelve labels. The experimenter supplies which source to associate with each target. Of the 1,152 source label pairs, 610 differed. Every seed acquired the unit pair for one meaning and the double-step pair for the other. Both magnitudes are possible in the supplied language. On 3,072 new source requests per meaning, both got every reference and exit trajectory right.

Now give the learner a task with four links in a new order. In the **ambiguous training** group even the 16 target labels are identical within each pair because nearer rivals are absent throughout target training. In the **informative training** group nearer rivals occur normally. Both are assessed on the same 768 paired standard test inputs, 32 in each of 24 layouts. The total is 1,536 requests. No evaluation answer changes the trained programs.

| Available operations | Ambiguous target training | Informative target training |
|---|---:|---:|
| Movement alone | 0 | 0 |
| Original 72 loops and movement, capped search | 789 | 800 |
| Entire cheapest tier | 789 | 768 |
| All cheapest in each stride length | 789 | 1,536 |
| Union of both learned libraries | 789 | 1,536 |
| Other twin's learned library | 42 | 0 |
| Matched learned library | **1,536** | **1,536** |

The distinction between the two swap tests matters. With informative training the wrong library never fit the 16 observations. With ambiguous training **all 48 swapped fits passed training**. Swapping matched libraries reproduced the other twin's answer reference on every test input, including the two target-label budgets. It was a reliably directed error, not just a broken model. With no nearer rivals, both readings agree. When every opportunity had a nearer rival, all swapped answers failed, while all matched answers and exit trajectories remained exact.

### A bound independent of search quality

The meanings agree on 21 and disagree on 747 of the 768 standard test inputs. A system with identical evidence and one prediction per input can get at most two credits on each agreeing pair and one elsewhere. The ceiling is therefore **2 × 21 + 747 = 789**. Randomising without a signal about the intended meaning cannot raise that ceiling in expectation. Several fixed methods attain it. On the ambiguous group, the paired gain over the fixed cost-per-stride vocabulary is 48.63 percentage points, approximate 95% interval 47.76 to 49.50 across layouts. Over swapping, the gain is 97.27 points, interval 95.52 to 99.01. These are constructed tasks with a controlled information difference.

The learned library gives the downstream search a route for using earlier evidence. It spends 48 extra labels per meaning to do so. It reused the right four-link computation even with four target labels. At sixteen, the matched ambiguous fits tried 12,378 total extensions versus 30,114 for the fixed cost-per-stride vocabulary. Erasing each nonterminal loop result on alternate rows removed all 3,072 live responses under intervention and preserved 3,072 controls. These are repeated interventions on the same 1,536 requests.

A single supplied bit identifying the correct source interpretation would also resolve the ambiguity if both algorithms and their alignment were provided. The learner has not autonomously identified when two tasks share a law. The experiment demonstrates that source feedback changed the acquired executable library and that the change caused an otherwise unattainable result **given the matched routing**. With distinguishing target examples, the inexpensive fixed vocabulary is just as accurate.

[Paired design](TWINS.md) · [Ambiguous training](tables/twins/silent/scores.csv) · [Informative training](tables/twins/twins/scores.csv) · [Fits and effort](tables/twins/silent/cost.csv) · [Paired estimates](tables/twins/silent/paired.csv) · [Program and swap checks](verify_twins.py)

# 4. Revising a representation and paying for it

## REWIRE-001

A loop learned in development uses its argument twice. The same occurrence tells it where to start and which symbol to compare with. A serial chain cannot directly express “continue from here using the value found over there.” This experiment exposes the second dependency as a separate input. Splitting this wire is a researcher-supplied edit. The learner has to decide when to use it, where both inputs come from, which loop to apply and how to compose the output. It can point the second input at the result of another computation.

There are four tasks per seed. One needs a single lookup. Two require successively using different symbols from a query. In the most interesting condition the required last key is itself addressed relative to the first retrieval. Sequences contain no field or record delimiters. Six easy initial examples suppress rivals and permit an accidental shortcut. Add examples with competing matches and replay the earlier labels. The search enumerates trees of up to 12 constructors, retaining a cheapest expression per vector of training references and sharing repeated expressions in the deployed graph. The library is from development seed 9000. The generator, tested separately, supplies hidden layouts and can score addresses without exposing them to synthesis.

| Permission given to the learner | Correct longer-stream references after 12 updates, out of 6,144 |
|---|---:|
| Keep the first fit | 1,790 |
| Refit with the two uses still tied | 1,536 |
| Permit one split | 3,132 |
| Keys may only be simple movements from the query | 4,595 |
| Try tied, expand on failure | 6,131 |
| Immediately permit independent operands | 6,131 |

Revision rose from 4,701 at one update to 5,650 at three, 5,956 at six and 6,131 at twelve. It expanded in 144/192 final fits. All 192 fit the complete 18 examples. The derived-key condition reached 1,536/1,536 across 48 layouts. Movement-only keys scored zero there. Keeping the first fit scored 239. Every longer-stream miss was in one triple-query layout, seed 730024. Its training shortcut survived 18 examples. The earlier ten-constructor pilot also failed a layout where an eleven-constructor expression later fit. An apparent missing operation can be an inadequate search bound.

At 96 deployed split sites in the derived condition, deleting the newly supplied key removed all 1,536 targeted responses, with all 1,536 control responses unchanged. Cutting an input causes loss of a dependent result. A stronger test modifies the observation itself. Removing the final matched symbol gave the stipulated next match in 1,469 cases and absence in 67, all correct. The reference came from the graph while the acceptable effect of removal was set by the researcher.

The conditional expansion policy gave **no advantage** over immediate permission here. It tried 383,284 extensions versus 318,360 and spent 0.429 versus 0.384 seconds on search. Both arms received the same precomputed tables. The full comparison paid 310.66 seconds to materialise 12,862,877 ordered pairs. A production implementation would have to control that cost before claiming an efficient revision strategy. At query time the chosen graph needs only the selected operands.

[Design and constraints](PORTS.md) · [Correctness, removals and sites](tables/ports/scores.csv) · [Discovery work](tables/ports/cost.csv)

## SQUARE-001

The expensive step prompted a separate engineering test. For a fixed comparison input, construct a one-step map that leaves a successful position unchanged and advances an unsuccessful one. Make absence absorbing too. Apply the entry movement once. Compose powers of the transition to cover exactly the remaining visit budget, then check whether the final position really passes. Induction on the number of transitions gives the first qualifying occurrence within budget, including at the last allowed visit. Each squaring doubles the number of transitions represented. The number of graph compositions grows logarithmically in the visit bound.

On all 192 earlier populations at 112 visits, the two schedules agreed at 26,562,206 unary and pair positions and on 4,608 fit decisions. Across these builds, 1,820,160 graph nodes became 59,904. Measured table construction fell from 170.05 to 7.95 seconds, **21.38×**. In a second process the comparison was 102.48 to 4.63 seconds, **22.14×**. All 192 comparisons favoured powers in both passes. These are within-run comparisons with varied order. The separate 310.66-second figure above includes different concurrent load. In a further randomized test over six programs per seed and nine horizons, all maps agreed. With only one visit, just 4/16 first-pass comparisons favoured powers, with a median ratio of 0.92×.

This is a supplied optimisation for pure deterministic transitions on an immutable input. It preserves the terminal map. Individual visit nodes, their costs and their edit surfaces disappear. Keep the original graph for causal tracing or replay at a particular visit. The number of within-row pairs is still quadratic. Avoid turning this disposable index into a second model representation.

[Proof scope and benchmarks](SQUARE.md) · [Paired replays](tables/power/times.csv) · [Random programs](tables/square/times.csv)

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

[Sharing design](SHARE.md) · [Training and probes](tables/share/train.csv) · [Orders and costs](tables/share/scores.csv) · [Historical design](HISTORY.md) · [Collapse losses](tables/history/loss.csv) · [Product partitions](tables/history/product.csv)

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

[Stream design](DRIFT.md) · [Every policy, uncertainty and retention](tables/drift/scores.csv)

# 6. Ordinary language as the teacher

Three studies separate ordinary word prediction, vocabulary formation and choosing which labels to inspect. There is no annotation of meaning or grammar. Gutenberg editions in the [corpus](corpus/) were already available locally. Rust removes the licence wrappers, lowercases alphabetic runs and preserves distinct unseen word identities. Adjacent examples overlap. The book and section, rather than the word, are important units of replication. The small number of books severely limits the conclusions.

## ACQUIRE-001

Use 65,536 consecutive Austen targets, each preceded by a 48-word window. The graph is given left and right moves, earlier and later same-token links, equality, conditional selection and a frequency-estimated word as fallback. The tree can compare two path results and return one accessible occurrence or the fallback. Greedy splitting optimises observed next-word hits. No path is annotated with its function. Missing outputs use the training mode, *the*. The graph can emit only that word or a word in the window. The upper limits with a perfect selector are 9,711 and 19,032 test hits respectively.

| Exact word hits | Later Austen, 32,768 | Melville, 65,536 |
|---|---:|---:|
| Most recent word | 32 | 91 |
| Window mode | 949 | 2,818 |
| Training mode or exact-window memory | 1,029 | 3,737 |
| Adjacency-only tree | 1,029 | 3,737 |
| Fitted single path | 1,210 | 3,974 |
| Earlier longest-suffix continuation | 1,213 | 4,017 |
| Fitted decision tree | 1,252 | 4,086 |
| Bigram with fallback | 3,965 | 4,884 |
| Trigram with fallback | 4,078 | 4,778 |

The best single fitted path was PR. It refers to the word after the previous occurrence of the last observed word. That familiar strategy arose from path search. The full tree got 3,073 training words versus 2,458 for the mode and 2,867 for PR. Its four leaves were LPRR, PRN, PRP and PR. All three branch tests compared a retrieved symbol with the learned prior. Full [tree definitions](tables/words/trees.csv) also include the two half-slice refits. Both half fits got 1,245 on the later Austen section and 4,077 or 4,141 on Melville. The larger fit was not uniformly better.

The full tree gained 481 hits and lost 258 relative to the prior on later Austen. It gained 1,076 and lost 727 on Melville. On the latter it correctly emitted 239/15,013 words unseen in the training vocabulary. The suffix baseline achieved 264. The overall tree accuracy of 3.82% and 6.23% falls well short of conventional count models. Three permutations of training labels produced 1,023–1,029 and 3,674–3,739. These comparisons support a modest learned recurrence effect, with little evidence of language understanding.

Removing earlier-equal links changed 9,590 and 20,179 selected references. Removal and reversal both returned accuracy to the prior. In a separate equivalence check we deliberately aligned the two learned development loops with the supplied link types and re-executed the graph. Every map check passed and all 98,304 selected references matched, including fallbacks. The alignment was ours. This demonstrates interoperability of a frozen acquired transformation with a real-text computation. It does not demonstrate that Austen alone taught that transformation.

[Protocol and sections](TEXT.md) · [Scores](tables/words/scores.csv) · [Graph interventions](tables/words/effects.csv)

## BRIDGE-001

Withdraw both same-token links from the proposal language. Enumerate 1,809 bounded expressions from adjacency and the generic loop constructor. Fit a word just outside 24 observed words, either to the right or to the left. These are separate fits. Using words to the right is a supplied curriculum and cannot count as causal next-word prediction. The source is the same Austen training section. Tests use additional sections. The words and prior are discarded before transfer.

The chosen forward expression was [0, 27]. It moves one place left, then repeats a left move, comparing one token further left with the token one place right of the loop origin. The mirror fit was [1, 37]. They encode shifted comparisons. They scored 2,754 and 3,182 training hits against 2,458 for the prior. Penalising structural cost selected [5, 0] on the reverse task at a cost of just one hit. That small difference matters for reuse.

| Fresh text | Forward hits versus prior | Reverse hits versus prior |
|---|---:|---:|
| Austen, 8,192 | 332 vs 289 | 381 vs 289 |
| Melville, 32,768 | 2,363 vs 2,341 | 2,684 vs 2,341 |
| Shelley, 16,384 | 870 vs 858 | 1,009 vs 858 |

Freeze the two loops and use them in 48 new four-link tasks, each with 16 target labels. On longer gaps the raw library got 1,024/1,536, the cost-penalised vocabulary 1,216, training from scratch 224, two cheap loops with random ties 128, left-context training alone 32 and random or shuffled-label libraries zero. Neither successful text vocabulary achieved **a single exact four-link trajectory** on that panel. The transferable effect is real within that search budget. The natural source provided no labels for the symbolic task. The 16 downstream examples still did. All 48 layouts share one text fit. The unsupervised cheap-tier result in Chapter 3 is a warning against inferring unique value from comparison with just two randomly tied operations.

[Protocol](BRIDGE.md) · [Rankings](tables/bridge/rank.csv) · [Text](tables/bridge/word_scores.csv) · [Transfer](tables/bridge/transfer.csv)

## ACQUIRE-002

Offline, expose a learner to the disagreements of graph programs on a pool of ordinary contexts. It sees which programs make identical predictions in each row. It can choose one row in a random block, then see the observed continuation. The sampler has no access to the other labels. It receives no external answers, and it does not actually change the text. Overlapping contexts already exist in the corpus. Computing all their predictions is expensive. Counting reveals here is a way of measuring information use.

Calibration on 2,048 separate Melville targets pooled candidates to 312 representatives, sacrificing distinctions invisible there. From 49,152 pool positions, reveal 3,072, one per block of 16. Fit by exact word hits across 48 random groupings. Full-label training and the prior are retrospective controls. The same 32,768 held-out Melville words were used throughout.

| Sampling rule | Mean training hits short of optimum | Mean held-out hits |
|---|---:|---:|
| Uniform | 31.29 | 2,227.15 |
| Minimum disagreement | 136.56 | 2,219.10 |
| Maximum disagreement | 3.69 | 2,211.27 |
| Adaptive committee | 2.94 | 2,211.10 |
| Half maximum, half uniform | 3.50 | 2,212.29 |
| Same mixture with inverse probability correction | 70.19 | 2,246.38 |
| Entire pool | 0 | 2,216 |
| Calibration mode | — | 2,307 |

Maximum disagreement reduced training regret but lost 15.88 held-out words versus uniform. The paired difference was −0.048 percentage points, approximate 95% interval −0.069 to −0.028 over groupings. This interval has no information about uncertainty across books. Even the full-label winner lost to the prior. Selection can accelerate learning a poorly transferring objective. The most successful sampling comparator was also far from optimal at fitting the pool. This is a concrete limitation of importing the earlier oracle-question result into ordinary corpus learning.

[Sampling protocol](CHOICE.md) · [All budgets and test sections](tables/choice/gains.csv)

# 7. Growing a loop and keeping a common explanation

## GROW-001

Take a development library containing two movements and two acquired comparison loops. A single operation in the original 72-loop language visits positions at intervals of one or two. Here we ask for an eligible repeated symbol at distances a, a+b, a+2b and so on, with b between three and eight. The label is a separate symbol one or two positions to either side of the eligible occurrence. Competitors in between carry the same symbol as the query. No marker identifies eligible positions. Only observations, a starting handle and the final symbol are exposed.

The new edit repeats the movement string on the entry and back-edge fields up to eight times. With tied repetition the two counts must agree. Independent repetition supplies 128 combinations across two directions, plus the two movements. This grows the original library into a larger one. The edit, field boundaries and maximum repetitions come from the researcher. The operation selected for the new task, the counts and the surrounding calls are learned. We have not shown that no pre-existing *composition* could solve the task, or that the learner invented the idea of changing the loop.

### Assigning credit before an intermediate can answer

Begin with all positions in each training row whose symbols agree with the observed answer. Follow the inverse images of the four parent maps up to twice. This marks positions from which a short continuation could succeed. Score each proposed edit by how many examples it takes into that set. In the two-sided version, first consider every starting reference reachable from the given handle in up to two parent calls. Each example casts at most one vote per edit. Keep the top six edited children with the four parents. Now search for a common program of up to six calls using those ten operations. No answer-dependent search occurs at test time.

All map effects come from the graph. This policy uses reachability of observed answers. It does not learn general causal importance. The radii deliberately cover the generator's query and answer displacements. A child can get full credit even when it needs a different continuation on every row. That is a serious potential error.

### Outcomes on longer streams

Each cell contains 32 paired layouts with 48 test cases each, after 16 labels. In the first column a=b. In the second a is smaller than b. The last column uses the same task as the second but the given handle is displaced by one or two positions. The training example count does not increase. The number of extra strides changes from zero through five in ordinary training to ten through twenty-two for these tests.

| Method | Aligned | Independent | Displaced |
|---|---:|---:|---:|
| Original 72 loops, even with tenfold budget | 0 | 0 | 0 |
| Tied edits only | 1,536 | 0 | 0 |
| Edited operation restricted to first call | 1,536 | 1,536 | 0 |
| Full independent expansion, structural costs | 288 | 624 | 624 |
| Full expansion, unit call costs | 864 | 864 | 864 |
| Full expansion, unit costs and tenfold budget | 864 | 1,008 | 1,008 |
| Random six children plus parents | 96 | 144 | 144 |
| Credit from two backward steps | 1,536 | 1,536 | 48 |
| Credit from both ends with shuffled support | 96 | 48 | 96 |
| Credit from both ends | 1,392 | 1,296 | **1,488** |

The displaced two-sided fits got 538, 1,345 and 1,488 of 1,536 longer answers at two, six and sixteen labels. At sixteen they found 31/32 programs. All found programs fit every observed label. Every long success also had the exact hidden loop exit. All 744 targeted intermediate cuts caused loss of the answer and 744 untouched controls stayed fixed. Denser rivals, an early eligible position and ordinary fresh draws all yielded the same 1,488. Seed 1520011 failed to fit. Eight children tied with 16 votes each. The intended single left step followed by repeated triples of left steps, operation 87, ranked eighth and was excluded by the six-slot limit. Search then hit the 20,000-extension cap. The 48 long tests count as failures. The original evidence scores are in row 36 of [the frozen models](runs/grow/edits.model).

In paired displaced layouts the gain over the enlarged unit-cost search was 31.25 points, approximate 95% interval 12.71 to 49.79. There were 11 wins, one loss and 20 ties. See [paired counts](tables/grow/paired.csv).

The simple first-call restriction was ideal in the two anchored families and entirely failed on displacement. The two-sided method gave up some anchored accuracy. Broader reachability introduces more false witnesses. The search cap was 20,000 per fit except in the large arms. Across the 32 displaced layouts, ranking used 1,019,179 relationship and support checks in 7.55 ms followed by 26,455 proposed calls in 6.74 ms. Full unit-cost search took 395,597 proposals in 125.77 ms, rising to 2,729,261 in 1.07 s for the larger budget. All of these figures exclude the common 17.59 seconds to build graph indices across the 32 layouts. We still paid for the full set of proposed maps.

[Growth protocol](GROW.md) · [Full table](tables/grow/scores.csv) · [Search work](tables/grow/fits.csv) · [Actual operation sequences](tables/grow/programs.csv)

## JOINT-001

The shortlist carries two risks. It removes a child permanently if it ranks below sixth. It also counts a possible continuation separately on each row without requiring the same continuation elsewhere. We put both under pressure using new displaced layouts. Replace every non-key symbol independently with one of four alternatives. The terminal symbol now often occurs at many positions. The hidden reference still has a precise identity. The comparison uses an otherwise paired population retaining unique fillers.

We supplied a stronger structural restriction to make exact study possible. Consider up to two parent calls, one middle operation from the chosen vocabulary, then up to two parent calls. There are 21 possible outer words on either side. The largest vocabulary has 130 middle choices. Thus the complete space has 57,330 factorizations per fit, with duplicates allowed. This matches the generator by design. A result in this study cannot be attributed to a general discovery of how to divide the program.

At every possible intermediate position, record a bit for each suffix word that reaches the observed symbol on that training row. For a proposed prefix and middle operation, read the resulting position for every example and intersect its suffix bits. A surviving bit names the **same suffix on every row**. Empty intersection safely rejects that combination. For fixed prefix, middle and suffix, a bit survives if and only if applying that complete expression matches every label. A zero reference has an empty mask. All candidates of the grammar are covered. This explains why the compact check and exhaustive enumeration must agree.

| Middle vocabulary, same outer grammar | Long repeated test after unique training | Long repeated test after repeated training |
|---|---:|---:|
| All independent edits | 1,280 | 1,280 |
| Two-sided shortlist plus parents | 1,248 | 64 |
| Original 72 loops and movement | 0 | 0 |
| Tied repetition only | 0 | 0 |

Forty seeds, 32 cases each, 16 training labels. The paired difference on repeated training was 95 percentage points, with 38 wins and two ties. Only two shortlists contained all the operations needed by the full winner. In 36/40 cases the shortlisted indices exactly matched the random subset, versus 0/40 under unique training. Repeated labels make many candidate middle positions plausible. A local vote loses its ability to prioritise. Every retained fit underwent the same exact completion check. **Keeping the larger vocabulary accounts for the accuracy gain.** Plain exhaustive enumeration of that vocabulary got the same answers. The common-witness bit set makes it cheap to perform that exact check.

| Repeated training labels per layout | Fitting factorizations across 40 layouts | Payloads right on 1,280 long repeated tests | References right | Exact loop exits |
|---|---:|---:|---:|---:|
| 2 | 68,205 | 246 | 1 | 0 |
| 6 | 197 | 1,100 | 1,058 | 1,058 |
| 16 | 83 | 1,280 | 1,280 | 1,280 |

All 40 winners fit their two labels. On the unique long test those early winners got **zero** references right. At 16 labels every long unique test was correct, every measured nonterminal cut removed the expected answer on 640 targeted cases, and all 640 controls stayed fixed. Even at 16 labels, only 18/40 layouts had a single surviving factorization. A factorization is a way of writing a program. Multiple factorizations may be operationally equivalent.

For the full independent alphabet, all 240 paired comparisons across three prefix sizes, two filler regimes and 40 layouts agreed on exact number of fits and selected program. At sixteen repeated labels, the compact method examined 109,200 prefix and operation pairs, used 90,280 mask slots across the 40 fits and took 23.78 ms including mask construction. Direct traversal tested 2,293,200 complete combinations in 144.28 ms, **6.07×** the time. Adding the same 23.61 seconds of graph preparation to each leaves only about a half-percent saving. The compact version was faster in all 40 pairs at this setting. The first target for optimisation is still building and sharing the underlying map effects. Larger dictionaries may also require multiple machine words per mask.

[Independent protocol](JOINT.md) · [All test panels](tables/joint/scores.csv) · [Support and work](tables/joint/fits.csv) · [Matched vocabulary check](runs/audit-joint.log) · [Rust code](src/grow/joint.rs)

### Can survivor count tell us when to commit?

A post-fit [diagnostic by surviving term count](tables/joint/survivors.csv) is instructive. At six repeated labels, all nine layouts with a unique factorization were perfect, as were 24 of the other 31. At sixteen, insisting on uniqueness would still defer 22 of 40 layouts, all of which in fact worked. The generator has a solution in the grammar and the labels are clean. Under those conditions a unique surviving factorization must include the generating solution. The observation gives no such guarantee once the grammar is wrong or a label is corrupted. Counting factorizations also overstates uncertainty when equivalent spellings remain. A better question for the next observation is which remaining programs actually disagree on that read.

# 8. Engineering and research decisions

## What came from the researcher

| Decision | Supplied | Acquired or estimated |
|---|---|---|
| Address | Occurrence identities, row scope, adjacency, starting handles, explicit equality and partial references. Earlier and later equal links were present only in the specified panels. | Paths, comparison sites and directions, operand wiring and intermediate query references |
| Extend | Finite movement and comparison syntax, bounded guarded recurrence, ability to split an operand or repeat a path field, outer grammar in the exact test | The generated terms chosen, entry and jump lengths, which calculations feed later ones |
| Select | Exact-fit or explicit loss, budget, agenda, tie ordering, prior family and frequency defaults | Scores, guard tests, response partitions, library membership and support for continuations |
| Commit | Greedy removal with replay, finite choice of policies, supervision by terminal symbols, declared source and target pairing | Winning programs, deleted operations, contingency branches and changes in active explanation |
| Retain | Scope of a read, dependency certificate, archive limit, admissible bit alternatives and prior over changes | Surviving hypotheses, observed sensitivity, ordering of splits, saved decisions and supported suffixes |

All fitting and prediction used Rust. The working computation used Knotrail occurrence maps, conditional nodes, dependency edges and interventions. Acquisition queried caches of those graph effects and verified selected terms by executing them. Search order, bit masks, frequency estimates and scoring are Rust algorithms outside the compute session. This is not a claim that the entire optimiser is itself an editable graph. The experimental grammar and generator code remain separate. Different panels have different hypothesis classes and budgets. There is no trained controller that chooses between them. The run used no neural comparator or teacher, no model-derived embeddings and no production checkpoint. Frequency, recency, exact memory, earlier matching context, n-grams, shuffled evidence, random proposals, larger search, passive observations and exhaustive controls were used where applicable.

Archive reopening retains evidence by design. Discovery outputs contain compact executable terms, but the audit files also contain metadata, statistics, seeds and alternatives. The file sizes in the receipts include that material. Learned text paths rely on a frequent-word fallback and cannot generate arbitrary new vocabulary. There is no direct test here of pronoun interpretation, arithmetic or human-level reasoning.

## Cost and reproducibility

The [reproduction guide](README.md) identifies all 23 input groups, commands, seeds and file conventions. [Verified receipts](tables/verified.csv) include 78 process records from 18 studies. We checked 3,104 fit or assessment records against fresh runs and 1,725 evaluation records against replay, excluding clocks. All frozen plans regenerated byte for byte. Source and executable checks include each study's original snapshot. The incomplete first audit is retained separately. A clean offline build reproduced samples of all earlier studies, including the full text selection and bridge inputs. The final offline build passed all 13 tests and [repeated 224 full fits and their 224 test runs](runs/final-repro.log) across TWINS, GROW and JOINT. These checks used a new build of the same Rust implementation on the same machine. See the [ledger](report/LEDGER.md) for failures and corrections.

| Study | Input rows | Fit or audit, s | Test, s | Peak MiB | All passes, s |
|---|---:|---:|---:|---:|---:|
| revision | 960 | 531.26 | 214.45 | 317.3 | 2070.96 |
| invent | 64 | 219.51 | 415.43 | 404.1 | 1524.65 |
| audit2 | 960 | 90.09 | — | 102.2 | 178.68 |
| alias | 64 | 45.28 | — | 35.5 | 95.68 |
| witness | 3 | 1.2 | — | 10.9 | 1.98 |
| ports | 192 | 342.2 | 72.7 | 224.4 | 729.5 |
| square | 16 | 12.07 | — | 91.9 | 22.19 |
| power | 192 | 195.08 | — | 245.4 | 313.45 |
| share | 144 | 13.75 | 382.46 | 348.6 | 768.83 |
| history | 144 | 484.9 | — | 80.9 | 811.89 |
| words | 3 | 19.19 | 59.41 | 229.5 | 159.07 |
| bridge | 1 | 187.02 | 32.1 | 103.8 | 442.74 |
| choice | 1 | 174.09 | 48.07 | 135.1 | 333.99 |
| novel | 40 | 476.64 | 30.99 | 77.8 | 684.76 |
| drift | 96 | 1.37 | 1.61 | 32.3 | 5.67 |
| twins | 48 | 324.18 | 21.32 | 126.1 | 586.89 |
| grow | 96 | 90.39 | 25.61 | 287.2 | 240.94 |
| joint | 80 | 48.84 | 8.22 | 71.2 | 128.01 |


Times are wall seconds summed across the named processes on a shared machine. A dash denotes a single-stage audit. All passes include repeat runs and any evaluation replay. Jobs could overlap, so the summed elapsed time can exceed the research window. These 78 processes consumed about 6,223 user CPU seconds and peaked individually at 404.1 MiB. This excludes builds, pilots, Python reporting, clean-room checks and concurrent processes. The main bottleneck was materialising and validating candidate effects. Selection time in isolation is a poor estimate of acquisition cost. Cached equal programs can have identical recorded times in several arms. Those times must not be added as independent work.

QLM was pinned to `1b97cb5dd08c3a92eca04b03e49319acf8a236e1`. Knotrail 0.7.7 was pinned to `48b4537ee1825a1fa9531697b785ea0726e22099` and is included in the [source tree](vendor/). Worktree branch `research/universal-revision-20261227` served as an isolated reference. This is a labelled spike. It uses Knotrail directly and does not implement production Address, qlm_program::exec and weighted selection contracts. The research implementation has no migration or checkpoint role. Archive it when the shared contracts can run the experiments or if the hypotheses fail.

## Recommended changes

1. **QLM acquisition.** Preserve unresolved alternatives as references with evidence scope. Attach support for a specific completion where possible. Let a heuristic prioritise work, and retain a way to regenerate a low-ranked candidate. An empty support set under one grammar means no fit there. It does not prove the world has no explanation.
2. **QLM consolidation.** Replay all affected examples after a vocabulary edit. Retain counterexamples and the version of each fit. Distinguish proof of equivalence, agreement on observed inputs and a small measured score difference. Preserve the earlier version when feedback reliability is uncertain.
3. **Knotrail execution.** Test a disposable powered-map index for pure bounded transitions. Gate it on full public-map equivalence and reject it for visit-level provenance or interventions. Investigate lazy pair domains, shared forward maps and inverse-image queries before expanding the vocabulary. Keep learned policy and task semantics out of the substrate.
4. **Knotrail sharing.** Associate reuse with an output, revision, dependency set and admissible variation domain. Preserve the original alternatives separately. Require a fresh check after edits to scope, domain or query. The experiment supplies a sufficient certificate for a small operation set only.
5. **Acceptance.** Before considering production integration, replicate the task through the shared Rust contracts, require cold and incremental parity on deterministic work, report costs including index creation, and include failure panels with relocated fields, noisy labels, unseen continuations and matched cheap priors. No promotion is recommended from this run.

## Next experiments, in priority order

1. **Discover the edit location and edit type.** Offer the same small generic graph rewrites at every type-compatible edge. Hide the useful phase, stride, port and number of outer calls. Reserve families requiring two genuinely new edits. Compare complete bounded enumeration, learned ordering and random ranking at matched total graph work. A win must persist when the grammar no longer reflects the answer's decomposition.
2. **Remove the source-routing assumption.** Interleave anonymous domains without task identifiers. Vary the number of genuinely distinguishing examples. A learner should preserve both predictions or abstain in indistinguishable cases, then commit when evidence becomes available. Include sources that are actively misleading and measure recovery of old capabilities.
3. **Test continuation support at scale.** Raise the number of possible suffixes beyond one machine word. Measure exact intersections, lazy recomputation and safe deletion under changed queries. Pair with an adversarial repeated-symbol distribution. Include the complete cost of generating candidate effects and the memory occupied by retained histories.
4. **Make corpus evidence earn the claim.** Use many disjoint documents with a streaming split. Give the learner a composable lexical frequency model as one possible output source. Require it to discover when to use a graph reference, without a researcher-designed copy rule. Compare prequential loss and paired held-out accuracy with smoothed counts, recency and equal-cost retrieval. Keep unseen-entity intervention controls.

The central open question is where new possibilities come from. This work found a way to keep useful possibilities alive and test them coherently once a researcher supplied their building blocks. The test of a more general learning mechanism is whether it can decide what to build next without being handed the right decomposition.
