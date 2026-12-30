# 6. Ordinary language as the teacher

Three studies separate ordinary word prediction, vocabulary formation and choosing which labels to inspect. There is no annotation of meaning or grammar. Gutenberg editions in the [corpus](../corpus/) were already available locally. Rust removes the licence wrappers, lowercases alphabetic runs and preserves distinct unseen word identities. Adjacent examples overlap. The book and section, rather than the word, are important units of replication. The small number of books severely limits the conclusions.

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

The best single fitted path was PR. It refers to the word after the previous occurrence of the last observed word. That familiar strategy arose from path search. The full tree got 3,073 training words versus 2,458 for the mode and 2,867 for PR. Its four leaves were LPRR, PRN, PRP and PR. All three branch tests compared a retrieved symbol with the learned prior. Full [tree definitions](../tables/words/trees.csv) also include the two half-slice refits. Both half fits got 1,245 on the later Austen section and 4,077 or 4,141 on Melville. The larger fit was not uniformly better.

The full tree gained 481 hits and lost 258 relative to the prior on later Austen. It gained 1,076 and lost 727 on Melville. On the latter it correctly emitted 239/15,013 words unseen in the training vocabulary. The suffix baseline achieved 264. The overall tree accuracy of 3.82% and 6.23% falls well short of conventional count models. Three permutations of training labels produced 1,023–1,029 and 3,674–3,739. These comparisons support a modest learned recurrence effect, with little evidence of language understanding.

Removing earlier-equal links changed 9,590 and 20,179 selected references. Removal and reversal both returned accuracy to the prior. In a separate equivalence check we deliberately aligned the two learned development loops with the supplied link types and re-executed the graph. Every map check passed and all 98,304 selected references matched, including fallbacks. The alignment was ours. This demonstrates interoperability of a frozen acquired transformation with a real-text computation. It does not demonstrate that Austen alone taught that transformation.

[Protocol and sections](../TEXT.md) · [Scores](../tables/words/scores.csv) · [Graph interventions](../tables/words/effects.csv)

## BRIDGE-001

Withdraw both same-token links from the proposal language. Enumerate 1,809 bounded expressions from adjacency and the generic loop constructor. Fit a word just outside 24 observed words, either to the right or to the left. These are separate fits. Using words to the right is a supplied curriculum and cannot count as causal next-word prediction. The source is the same Austen training section. Tests use additional sections. The words and prior are discarded before transfer.

The chosen forward expression was [0, 27]. It moves one place left, then repeats a left move, comparing one token further left with the token one place right of the loop origin. The mirror fit was [1, 37]. They encode shifted comparisons. They scored 2,754 and 3,182 training hits against 2,458 for the prior. Penalising structural cost selected [5, 0] on the reverse task at a cost of just one hit. That small difference matters for reuse.

| Fresh text | Forward hits versus prior | Reverse hits versus prior |
|---|---:|---:|
| Austen, 8,192 | 332 vs 289 | 381 vs 289 |
| Melville, 32,768 | 2,363 vs 2,341 | 2,684 vs 2,341 |
| Shelley, 16,384 | 870 vs 858 | 1,009 vs 858 |

Freeze the two loops and use them in 48 new four-link tasks, each with 16 target labels. On longer gaps the raw library got 1,024/1,536, the cost-penalised vocabulary 1,216, training from scratch 224, two cheap loops with random ties 128, left-context training alone 32 and random or shuffled-label libraries zero. Neither successful text vocabulary achieved **a single exact four-link trajectory** on that panel. The transferable effect is real within that search budget. The natural source provided no labels for the symbolic task. The 16 downstream examples still did. All 48 layouts share one text fit. The unsupervised cheap-tier result in Chapter 3 is a warning against inferring unique value from comparison with just two randomly tied operations.

[Protocol](../BRIDGE.md) · [Rankings](../tables/bridge/rank.csv) · [Text](../tables/bridge/word_scores.csv) · [Transfer](../tables/bridge/transfer.csv)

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

[Sampling protocol](../CHOICE.md) · [All budgets and test sections](../tables/choice/gains.csv)
