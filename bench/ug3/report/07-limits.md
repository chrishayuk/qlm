## 7. Is earlier experience buying more than extra compute?

These two additional qualifications used the unchanged executable from STRESS with new inputs and independent seed ranges. The questions, budgets and scoring rules were recorded before scoring their populations. No new operation was fitted to any preceding evaluation.

### BUDGET • challenge the comparison with longer searches

The same source programs and 48 mixed demonstrations per environment were used in each comparison. Before scoring the held tests, vary the revision allowance and maximum number of residual proposals. A maximum of four does not require all four to be proposed or used. Each of 24 environments has 72 new cases per family. Target time is measured for the entire arm, including binding if used, across the 24 environments. It excludes the cost of creating the source histories.

| Passes | Imports allowed | Train / 1,152 | Stories / 1,728 | Symbolic / 1,728 | Both / 3,456 | Target time |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 320 | 151 | 463 | 614 | 1.03 s |
| 2 | 4 | 807 | 1,070 | 1,155 | 2,225 | 1.90 s |
| 6 | 0 | 777 | 959 | 851 | 1,810 | 4.32 s |
| 6 | 4 | 1,049 | 1,465 | 1,364 | **2,829** | 5.03 s |
| 12 | 0 | 953 | 984 | 898 | 1,882 | 9.92 s |
| 12 | 1 | 1,058 | 1,092 | 1,316 | 2,408 | 9.75 s |
| 12 | 2 | 1,114 | 1,434 | 1,378 | 2,812 | 7.88 s |
| 12 | 4 | 1,115 | 1,464 | 1,360 | 2,824 | 8.07 s |

History at six passes beat empty at twelve in **23 of 24** environments. The mean gain was 27.40 points, with descriptive interval +18.98 to +35.85. The two treatments examined 8.79 million versus 19.46 million candidate replacements and 1.48 million versus 10.57 million guard checks. The source bank added 6.11 s of revision work to the six-pass arm. Charging these times once gives 11.15 s before assessment, above 9.92 s. At equal six-pass limits history took longer on this population. A speed advantage depends on reuse and on the competing search policy.

The extra passes with history increased training hits from 1,049 to 1,115 and reduced held references from 2,829 to 2,824. There is little evidence for four imports over two in this setup. At twelve passes with one import, five scans hit the check cap. The number of imported programs and the opportunity to reuse them matter separately from how long search continues. [Protocol](BUDGET.md) · [cost and accuracy](tables/budget/scores.csv) · [all seeds](tables/budget/seeds.csv)

### DOSE • compare different target sample counts on the same cases

For 16 new environments, take nested training prefixes of two fixed 120-scene streams and shuffle the pooled observations. There are six revision passes. At every prefix score only the same final 72 scenes per family. The saved evaluation files include all observations after the prefix. The aggregation verifies the Rust totals and then counts correct references on this fixed tail. Substantial variation in the bank result across replications, even at the same exposure, makes same-seed contrasts important.

| Labels per family | Bank / 2,304 | Empty / 2,304 | Bank on boundary probe / 1,152 | Fits all training labels, bank / 16 |
|---:|---:|---:|---:|---:|
| 2 | 897 | 174 | 295 | 16 |
| 4 | 1,701 | 266 | 714 | 15 |
| 8 | **1,885** | 1,038 | 803 | 14 |
| 16 | 2,012 | 1,199 | 819 | 13 |
| 24 | 2,028 | 1,331 | 586 | 13 |
| 48 | 2,007 | **1,360** | 429 | 11 |

At eight labels per family with history, accuracy was **81.8%**, versus **59.0%** starting empty with 48 per family. Fifteen environments improved and one tied. The paired gain of 22.79 points has a descriptive interval of +15.04 to +30.53. The bank used 16 target demonstrations against 96, but had already consumed 240 source demonstrations per environment. Counting them once yields 256 versus 96 examples. This is sample efficiency in the new situation. It does not show better lifetime data efficiency.

Two observations per family gave perfect training fits with history but only **38.9%** on the common tail. More examples did not reliably improve the boundary probe. The probe fell from 819 correct at 16 examples per family to 429 at 48. More same-convention data can select a brittle rule with high support. There is no evidence here that simply extending training will eliminate incidental cues. [Protocol](DOSE.md) · [curves](tables/dose/scores.csv) · [paired outcomes](tables/dose/paired.csv)

## 8. What survived ordinary English?

Two experiments used unfiltered next words from the supplied local Gutenberg editions, one with lexical outputs and one with the recursive editor. Tokens are lowercase alphabetic runs without the Gutenberg wrappers. A window contains the preceding 24 tokens, including already observed words at preceding evaluation positions. No future token or prediction from another system is an input. A repeated surface occurrence is available only through the fixed stream adapter. Earlier researchers used these books. Training spans can overlap older training data. Evaluation uses other documented offsets. These are contiguous text samples from three books, not a general language benchmark.

### PROSE • conditional read lists with learned vocabulary outputs

Train on 32,768 consecutive Austen targets beginning at offset 2,400. Permit 24 clauses and 48 frequent training labels as candidate constants. The fitted list got 2,541 training hits. Only one output clause read a local position, using previous equal followed by right. Conditions can themselves use the occurrence graph. Other clauses could emit learned word constants. The table records correct next words on every target.

| Text and offset | Model | Erase equal links | Unigram | Backed-off trigram | Local emissions correct / made |
|---|---:|---:|---:|---:|---:|
| Austen 80,000 · 4,096 words | 307 | 297 | 196 | **445** | 25 / 499 |
| Melville 206,000 · 8,192 | **641** | 610 | 595 | 529 | 83 / 1,238 |
| Shelley 72,600 · 2,048 | **150** | 150 | 87 | 144 | 10 / 224 |

Austen fell well short of the trigram. On that same section, removing equality from training gave 303, restricting outputs to references gave 97 and shuffling training labels gave 186. In Melville the smallest 8,192-position fit actually got 667, more than the larger fit. Removing equal edges changed 1,197 Melville predictions but only 31 net hits. A net improvement on a book can come largely from frequent words. It does not demonstrate role induction or consistent scaling. [Protocol](PROSE.md) · [clauses](tables/prose/clauses.csv) · [scores](tables/prose/scores.csv)

### READ • the same recursive editor with no lexical output

This is the stricter cross-domain test. Fit on each of four Austen stretches, 16 packets of 120 consecutive positions each. Up to six revisions per packet use exactly the mixed study's engine. A model may reuse programs acquired on earlier packets. A separate 512-word development section chooses one graph for deployment. Shuffled training targets also get that legitimate selection signal. No n-gram or other conventional fallback participates in generation. The following are **mean correct counts** across the four fits against the same held positions. Fractional counts reflect this averaging.

| Held words and offset | Empty | Earlier programs | Shuffled | Local mode | Unigram | Trigram | Reachable |
|---|---:|---:|---:|---:|---:|---:|---:|
| Austen 67,900 · 2,944 | 69.5 | 75.75 | 59.25 | 73.5 | 108.5 | 181.75 | 590 |
| Melville 111,200 · 4,096 | 176.5 | 175.25 | 150.75 | 242.75 | 290 | 277.75 | 818 |
| Shelley 18,800 · 4,096 | 121.25 | 126.75 | 106.5 | 162 | 205.75 | 255.75 | 859 |

The best possible pure address read here is limited to roughly 20% of targets. Even within that ceiling the recursive editor captures only a small fraction. On Melville, the history model averaged 14 hits on the 77 reachable targets unseen during training and validation. Erasing equality links reduced all-word hits from 175.25 to 91.5. It really uses occurrence structure and is still behind unigram on all three texts. Gains from earlier programs over independent fits are small and inconsistent. The supplied repeated-word relation is doing substantial work. This is negative evidence for the present learner as a general mechanism for ordinary word prediction.

[Protocol](READ.md) · [per-block results](tables/read/blocks.csv) · [reference outcomes](tables/read/scores.csv) · [baselines](tables/read/base.csv)
