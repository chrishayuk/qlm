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

The displaced two-sided fits got 538, 1,345 and 1,488 of 1,536 longer answers at two, six and sixteen labels. At sixteen they found 31/32 programs. All found programs fit every observed label. Every long success also had the exact hidden loop exit. All 744 targeted intermediate cuts caused loss of the answer and 744 untouched controls stayed fixed. Denser rivals, an early eligible position and ordinary fresh draws all yielded the same 1,488. Seed 1520011 failed to fit. Eight children tied with 16 votes each. The intended single left step followed by repeated triples of left steps, operation 87, ranked eighth and was excluded by the six-slot limit. Search then hit the 20,000-extension cap. The 48 long tests count as failures. The original evidence scores are in row 36 of [the frozen models](../runs/grow/edits.model).

In paired displaced layouts the gain over the enlarged unit-cost search was 31.25 points, approximate 95% interval 12.71 to 49.79. There were 11 wins, one loss and 20 ties. See [paired counts](../tables/grow/paired.csv).

The simple first-call restriction was ideal in the two anchored families and entirely failed on displacement. The two-sided method gave up some anchored accuracy. Broader reachability introduces more false witnesses. The search cap was 20,000 per fit except in the large arms. Across the 32 displaced layouts, ranking used 1,019,179 relationship and support checks in 7.55 ms followed by 26,455 proposed calls in 6.74 ms. Full unit-cost search took 395,597 proposals in 125.77 ms, rising to 2,729,261 in 1.07 s for the larger budget. All of these figures exclude the common 17.59 seconds to build graph indices across the 32 layouts. We still paid for the full set of proposed maps.

[Growth protocol](../GROW.md) · [Full table](../tables/grow/scores.csv) · [Search work](../tables/grow/fits.csv) · [Actual operation sequences](../tables/grow/programs.csv)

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

[Independent protocol](../JOINT.md) · [All test panels](../tables/joint/scores.csv) · [Support and work](../tables/joint/fits.csv) · [Matched vocabulary check](../runs/audit-joint.log) · [Rust code](../src/grow/joint.rs)

### Can survivor count tell us when to commit?

A post-fit [diagnostic by surviving term count](../tables/joint/survivors.csv) is instructive. At six repeated labels, all nine layouts with a unique factorization were perfect, as were 24 of the other 31. At sixteen, insisting on uniqueness would still defer 22 of 40 layouts, all of which in fact worked. The generator has a solution in the grammar and the labels are clean. Under those conditions a unique surviving factorization must include the generating solution. The observation gives no such guarantee once the grammar is wrong or a label is corrupted. Counting factorizations also overstates uncertainty when equivalent spellings remain. A better question for the next observation is which remaining programs actually disagree on that read.
