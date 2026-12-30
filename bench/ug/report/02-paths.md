## 2. Search, reuse and counterfactual repair

### Inferring reference walks

Given a starting occurrence, the learner sees padded records of arbitrary symbols in a shuffled order. The hidden walk uses one of four offsets at each stage. The most recent record for a key is authoritative. The ten supplied relations are left, right, row start, row end, first, last, previous or next equal symbol in another row, and same column in the preceding or following row. The learner does not receive the offsets or a walk length as a program. I chose the search caps by experimental regime.

A partial solution is a vector of references. I computed the distance from each reference to **any** occurrence of a training label by reverse search. The stronger version pairs examples and requires a proposed repair to apply identical operations to both. Each pair can still choose a different continuation. This relaxation steers a beam toward compatible future computations. It is supervised reverse reachability. The fit does not have a teacher's causal trace.

| Sparse data, 12 examples per fit | 4 links, 80 seeds | 8 links, 80 seeds | 12 links, 64 seeds |
|---|---:|---:|---:|
| Paired backward search | 100.0 | 29.5 | 2.1 |
| Independent distances | 60.5 | 1.1 | — |
| Wrong operation pairing | 58.5 | 1.5 | — |
| Forward beam | 2.3 | 1.1 | — |
| Double beam with paired distances | 100.0 | 53.0 | — |
| Learned single-link dictionary, forward only | — | 100.0 | 100.0 |
| Compressed dictionary, forward only | — | 98.8 | 100.0 |
| Frequent substrings | — | 3.8 | 0.0 |

At four links the paired advantage over independent distances was 39.5 points, approximate range 28.9–50.1. The matched misalignment cost 41.5 points. Random proposals scored 0.9%, the nearest normalised example 0.74%, global recency 2.03%, frequency and exact memorisation zero. The paired beam examined a median 690 candidates versus 770 independent, but charged 98,313 preprocessing visits versus 11,161. Pair tables grow as the product of the two occurrence counts. It takes work to buy this guidance.

### What transferred

I supplied a curriculum. One dictionary came from four separately learned one-link problems, 12 examples each, covering every offset. The second came from 16 independently fitted three-link problems with 12 examples each. A greedy description-length search fitted up to eight recurring fragments using the shortest encoding of each solved walk. The four natural fragments appeared as the entire compressed dictionary on 77 of 80 eight-link seeds. They locate the latest equal key and move left or right once or twice. These fragments are learned model data. Their utility depends on the supplied equality, ordering and composition operations.

The restriction to dictionary entries does much of the work. With eight links, allowing primitives alongside the single-link bank scored 58.8%, and shuffling the operations within entries scored 7.5%. With two target examples the exclusive bank and forward search gave 100% on 64 seeds against 0.29% for the paired primitive beam. At 24 examples the latter reached 64.3%. The bank brought 48 additional labelled source worlds. No claim of learning from two examples in isolation is justified. Reversing record chronology without feedback drove the bank to zero.

At eight links the median primitive fit took 192 ms, examined 1,570 candidates and used roughly 68 serialised model bytes. The one-link bank took 26 ms to acquire plus 5.9 ms for 44 forward proposals, 84 model bytes including its dictionary and 3.8 ms for direct evaluation of a 32-world batch. The longer curriculum cost 663 ms before dictionary selection and a 5.5 ms target fit. These are separate medians. Compression may be useful if amortised. It loses on a single task here.

### A counterexample to judging computation by accuracy

The dense generator makes other fields valid transitions and lets paths meet again. A held-out route scores the cross-row entry and exit references in order. This is stricter than terminal accuracy, although it can miss within-row detours. A finite join executes half-programs and compares all combinations through the first fitting depth within caps of 512 maps on either side and 350,000 pairs.

| Dense worlds | Answer | Route |
|---|---:|---:|
| Three links, 12 examples, paired primitives | 56.3 | 40.7 |
| Five links, 12 examples, learned one-link bank and join | 90.5 | 80.0 |
| Eight links, 12 examples, paired primitives | 29.4 | 0.0 |
| Eight links, 12 examples, bank and forward beam | 38.2 | 0.0 |
| Eight links, 12 examples, bank and backward distances on bank maps | 57.7 | 2.5 |
| Eight links, 12 examples, bank and join | 66.1 | 13.8 |
| Eight links, 24 examples, bank and join | 86.1 | 53.1 |

For eight links and 12 examples the join achieved perfect training scores for all 80 fits. Only two had a single shortest solution. The median was 29 ties and 87,380 combinations. The answer advantage over the bank-map beam was 8.4 points, range 2.9–13.9. Switching to sparse worlds removed accidental convergence. Accuracy there was 13.8%, exactly the dense route rate. Doubling the demonstrations to 24 reduced median ties to three. On the 64 matched seeds route accuracy rose 37.5 points, range 25.5–49.5. The solver can find a fitting program while the evidence remains insufficient to identify it.

### Can edits repair a learned program?

First fit ten worlds with one version of each record. Then provide eight further answers involving competing versions. A Knotrail probe substitutes one operation and runs the affected dependencies. A strict strategy accepts a lower terminal loss, a plateau strategy can also accept a tie. The guided strategy breaks ties by the total remaining paired repair distance across prefix states. It sees no intermediate targets. Every round tries bounded single replacements. The maximum budgets below are matched. Early stopping leads to different actual work.

| Test after adaptation, 80 seeds each | Four links, 450 probes | Six links, 720 probes |
|---|---:|---:|
| No updates | 2.5 | 0.0 |
| Random order, strict improvement | 18.8 | 3.8 |
| Plateau walk | 70.0 | 23.8 |
| Backward-guided edits | 100.0 | 98.8 |
| Fresh fit on all 18 examples | 100.0 | 100.0 |

At six links guidance gained 75.0 points over the plateau walk, range 65.5–84.5. At the smaller four-link cap of 90 attempts it lost, 18.8% against 22.5%. Prioritising the first undefined operation reached only 16.2%. The high-budget six-link guided fit used a median 405 probes and 325 ms, versus 167 ms for a fresh fit. Guided timing includes cold verification on up to four probes, and the original ten-example fit is additional. A good local probe does not establish a cheaper learner.

All 160 starting fits were perfect on their old demonstrations. Charging only new loss damaged old answers in 8 of 80 four-link fits and 2 of 80 six-link fits. High-budget guided editing preserved the old answers throughout the final models. One lower-budget six-link guided fit regressed. Replay as part of a summed objective is not a hard preservation guarantee.

**Incremental execution.** All 229,554 attempted edits restored the original result and recorded provenance. For a matched sample from the two high-budget guided arms, the same intervention was also installed in a new session on the same graph. Across 632 comparisons the warm path used 5,067 operations against 31,428 and 0.330 s against 4.707 s summed. That is 84% fewer operations and about 14 times less measured time for these probes. A separate cold observe-then-intervene check also required equal provenance. The comparison excludes building the stored graph and covers early probes only. The assignment of credit still comes from labelled loss and a hand-chosen relaxation.

### What the loop learned

I provided bounded repetition until a body becomes undefined. The search tried fixed walks, repeated walks and then single presence, absence or self-reference guards inside promising bodies. Training saw one to three links. The guarded program got 100% on eight-link tests including a terminal alias and at the bound of 24. At 25 it refused every case. Best fixed and unguarded alternatives stayed below 1% on the clean eight-link family. Redirecting the relevant reference led to the other terminal, removing it returned the query and unrelated edits preserved the result on all 1,024 alias cases. Returning the query on a missing first step is supplied loop semantics.

The generic route scorer skips repetition and writes a placeholder zero. A separate post-freeze unrolling audit checked each body execution against the simulator, then remapped all symbols and reversed batch order. It matched all 1,024 routes in each of clean, alias and 24-step tests, plus the executed prefix on every overrun. Changing the gap, allowing leading padding, or reversing chronology each reduced accuracy and exact routes to zero. The guard learned a position convention. It did not induce a universal stopping rule. See runs/unroll.
