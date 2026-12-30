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

[Design](../NOVELTY.md) · [Selected identities](../tables/novel/match.csv) · [Transfer](../tables/novel/scores.csv)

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

[Paired design](../TWINS.md) · [Ambiguous training](../tables/twins/silent/scores.csv) · [Informative training](../tables/twins/twins/scores.csv) · [Fits and effort](../tables/twins/silent/cost.csv) · [Paired estimates](../tables/twins/silent/paired.csv) · [Program and swap checks](../verify_twins.py)
