## 4. When does experience compound?

### GROW-002 • an expanding library

Source tasks use five anonymous maps. Four random length-three programs form the first wave. Later targets combine two distinct previous programs and one primitive in an unknown order. No names, boundaries, generative code or target lengths are passed to the sequence search. The program chosen from 12 examples becomes available as an action, alongside all primitives. Calls expand back into executable code. Each row covers four tasks in each of 24 curricula. Twelve training scenes have 13 nodes and unique values. Each task has 32 fresh larger test scenes, including noninjective maps. The search ceiling is 40 actions, 13,500 states and 18,000 attempts. Equal caps do not imply equal amounts of prior training.

| Primitive length | Exact with history / 96 | Empty / 96 | Relabelled history / 96 | Attempts with history | Empty attempts |
|---|---:|---:|---:|---:|---:|
| 7 | 96 | 96 | 96 | 9,504 | 89,760 |
| 15 | 96 | 0 | 0 | 18,720 | 1,295,904 |
| 31 | 96 | 0 | 0 | 31,008 | 1,295,904 |

At length seven, search took 11.8 ms across the history arm versus 35.8 ms empty. At length 31, 31.3 ms of history search produced 3,072/3,072 correct references. Scratch spent 487.8 ms and hit bounds. Historical exposure costs up to 144 prior examples per curriculum before the final wave. The first three waves in the real retention log used 31,584 attempted expansions across all curricula. Immutable source replay gave 12,288/12,288 references over the four stored waves. Preserving an unchanged prior by construction is a weaker result than avoiding interference after editing shared definitions.

On the last wave with history, 1, 2, 3, 4, 6 and 12 examples gave respectively 0, 1, 33, 85, 96 and 96 exact programs. Randomizing library order or keeping only the most recent wave preserved all 96 at 12 examples. Removing the latest wave left 1/96. Two new external operations were easy, 96/96. One internal mutation gave 13/96. The clearest negative transfer came from unrelated length-eight words. Empty search got **96/96** in 89.5 ms. History got **19/96** in 679.1 ms. A larger unfiltered vocabulary can crowd out the useful search.

[Protocol](GROW.md) · [curves](tables/grow/scores.csv) · [retention](tables/grow/retention.csv)

### SPLICE • opening earlier knowledge

A further search can replace any one interval inside one name in an unknown composition. Empty intervals and identity replacements permit insertion and deletion. The solver uses forward execution and inverse demands to index possible joins. This is an explicit prior of one contiguous change. Training requires invertible actions and unique demands. It is not a general answer to multiple interacting errors.

| Change to a hidden target | Exact expanded code / 64 | Existing names only | Random | Correct parent and literal site |
|---|---:|---:|---:|---:|
| One substitution | 64 | 8 | 1 | 56 |
| Insert | 64 | 24 | 2 | 36 |
| Remove | 64 | 19 | 0 | **0** |
| Three to one | 63 | 2 | 0 | 42 |
| Two separated changes | 6 | 1 | 0 | 0 |
| Unrelated target | 4 | 16 | 0 | 0 |

Each set covers 16 new curricula with four targets per curriculum. A deleted symbol can be explained by a different parent that produces the very same expanded word. Even exact executable code recovery gave no joint parent-and-site recoveries in that cell. In the substitution arm, the sweep accounted for 702,482,724 descriptions in completed sweeps. It did not deploy that many whole programs. Random draws were matched to lookup and insertion counts up to 180,000, not to all represented descriptions. The shifted bank solved zero substitutions. Counts, time and bounds are separate in the [raw table](tables/splice/scores.csv) and [protocol](SPLICE.md).

### TRANSFER-002 • which library applies?

Forty environments each have two eight-action laws. The first eight demonstrations make their channels coincide in pairs. A randomly ordered library contains both alternatives, two near misses and four unrelated acquired programs. Additional observations expose independent channels, with four possible terminal symbols. The two laws use the same inputs, so only differences in the observed terminal evidence can distinguish them. All 520 source fits, including reserves, reproduced the source words. Test graphs grow and use unique values. Both laws count in each environment.

| Additional observations | Right source / 80, direct | Exact direct targets / 3,840 | Right source / 80, flanked | Exact flanked targets / 3,840 |
|---|---:|---:|---:|---:|
| 0 | 21 | 1,102 | 21 | 442 |
| 1 | 48 | 2,355 | 31 | 1,188 |
| 2 | 71 | 3,423 | 52 | 2,402 |
| 4 | 79 | 3,796 | 76 | 3,660 |
| 8 | 80 | 3,840 | 80 | 3,840 |

With no distinguishing observations, supplying the matching bank gave 3,840/3,840 direct answers and supplying its twin gave 124. This measures a researcher-supplied prior. It cannot demonstrate independent selection. On input pairs with different required answers and identical evidence, even a perfect deterministic chooser must miss at least one. With eight distinguishing observations, the empty learner reconstructed 79/80 direct words and got 3,794/3,840 references. Add an unfamiliar primitive to each end and it scored zero under the cap. The mixed learner still achieved 3,840. The corrupted bank failed both full-evidence tasks. The result establishes joint value for discriminating evidence and reusable structure, within a shared alphabet. It makes no claim that target data always identify the applicable history.

[Protocol](TRANSFER.md) · [scores](tables/transfer/scores.csv) · [library switches](tables/transfer/controls.csv)
