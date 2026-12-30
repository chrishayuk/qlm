# Can a graph learn what to compute?

**QLM universal graph research · 27 December 2026 · Isolated Rust experiments**

## Executive summary

**Yes, within a supplied language of possible computations. A general learning algorithm remains unproven.** From terminal answers, the learner recovered which anonymous symbols should change a reference, which occurrences to compare, where to write and in which direction to read. The acquired rules ran as graph computations. The researcher still chose the representation, register, primitive operations, grammar, search procedure and access to feedback.

1. **Correct answers hid incorrect computation.** On flat strings with permanently paired symbols, all 64 fits answered every paired test correctly. Only nine identified the complete rule. Randomising companions in 16 of 32 demonstrations, without changing one answer, raised this to 64 of 64.
2. **Retain competing explanations and ask where they disagree.** In a fresh 96-population study, three selected masking questions recovered the exact rule 94 times. Random questions recovered it 21 times. Both failures had already lost the truth to a shorter description. In another study, collapsing apparently equivalent explanations left 87 of 96 fits with no survivor after further feedback.
3. **Separate programs can compose.** Combining eight independently acquired dictionaries reproduced every reference in 384 new interleaved episodes under a supplied common order. Previously perfect sources with a conflicting reading direction kept only 45.5% of their old-task accuracy. The experiment supplied the merge and scope convention.
4. **Test the surviving explanation too.** Retaining old predicted effects helped expose 95 of 96 hidden exceptions in six questions, versus zero if only current disagreement guided selection. The advantage weakened sharply for exceptions conditional on time. Detection meant that no candidate survived. The learner could not invent a missing explanation.
5. **Incremental execution saved work on local edits.** Incremental graph probes used 84% fewer operations in a matched audit. Grouping 4,096 alternative programs by their behaviour on each input was about 25 times faster than the fully batched control on a small timing panel. At eight alternatives, batching won. On one repair problem a clean refit was faster and more accurate than guided edits.

**The most promising engineering result came from a later stress test.** A shared graph preserved 4,096 distinct histories in 25 states across twelve steps. The maximum at any step was two. When every choice was needed again much later, a single step needed all 4,096 states in this representation. The lifetime of an unresolved choice mattered more than the number of possible histories. This was an execution rule I supplied. It remains to be learned.

The clearest next experiment is to let a contradiction reopen the search over previously excluded explanations, then measure recovery, interference and work on unseen contexts. Keep this as research. The runs supply no basis for model promotion, natural-language understanding or a universal mechanism that discovers its own representation.

[Reproduction guide](REPRODUCE.md) · [Design and prior work](DESIGN.md) · [Evidence checks](REPLICATION.md) · [Resources](tables/resources.csv)

## 1. Research boundary

The question was whether a learner can infer **what to compute**, expose references that another computation can consume, and retain enough uncertainty to survive interventions. I tested this with no teacher traces, pretrained weights, model checkpoints, operator meanings or semantic intermediate labels. The researcher built the generators and restricted the hypothesis languages. Each world supplies the answer to a query at training time. Some experiments buy further answers from the simulator. The oracle never contributes learned parameters. This is one researcher's synthetic evidence, without independent certification.

### What motivated these tests

| Earlier work reviewed | Gap tested here |
|---|---|
| QLM occurrence acquisition, GRAPH-USE-004 and MID-COMPOSE-002 | Can endpoint feedback recover the reference-producing program behind a prediction, including the timing of writes? |
| LARQL CRACK 001–020 and UNIVERSE 006–007 | A correct endpoint need not identify the path. Count actual intermediate references and compare with independently generated histories. |
| GRAPH 062–090 | Reduce supplied alignment. Start with a marked query, work down to flat strings, then let the learner choose individual edits within a generic menu. |
| CONVERGE 021 and 024–027 | Equal results can mask incompatible future behaviour. Preserve the explanations and make them disagree experimentally. |
| FORMAT 002, local FORMAT 012 receipts and Glimmer graph execution | Interventions and faithful replay are available. Test whether they improve acquisition and what the cost is. |

The local evidence consulted is indexed in DESIGN.md and STATUS.md. No historical weights, experimental routines, evaluation corpora or hidden labels from that work entered the fits. The earlier work motivates the questions. It is not a numerical baseline on these new worlds.

### Common substrate and what varies

QLM base 3ea9c143b8ca79ca5220659753e9ef002ff69770 provided the architectural boundary. The isolated Rust experiment executes predictions directly through Knotrail 0.7.7, revision 48b4537ee1825a1fa9531697b785ea0726e22099. It does not call QLM's production Address, program executor or weighted selection. No checkpoint, engine, interface, data or release change. The exemption is confined to a research spike. Its exit condition is to discard the prototype if shared machinery can express and verify these reference operations.

The graph stores a batch of observations and directed dependencies between operations. A partial map takes each occurrence to another occurrence in the same world, with zero for absence. Compose by using the first reference as an address into the next map. Equality may inspect the payload without merging equal occurrences. An observation changes an actual graph value. Later reads use those results. The simulator tracks intended histories separately. Only the assessment code and labelled objectives may use the oracle. Search in Rust uses derived inverse indices, feasibility domains, proposal lists, products of possible assignments and score tables. Those are outside the Knotrail scheduler in the primary runs. A supplemental experiment in section 6 moves the alternative states and their incoming edges into typed Knotrail values. They are not another inference executor. There is no claim that every search operation, every cell of a batched node or every loop iteration is a separately editable graph node.

| Decision | Actual implementation | Still supplied |
|---|---|---|
| Address | Infer paths or conditional reads that yield occurrence references | Query anchor, legal relations, local windows and observation encoding |
| Extend | Extend prefixes, test operation replacements, join partial maps or restrict possible assignments | Grammar, direction options, combination and search budgets |
| Select | Rank on endpoint loss, inverse reachability, feasibility or structural cost | Objective, tie order and family of search algorithms |
| Commit | Choose a forced answer or retain a set and report consensus | Conditions for asking, refusing and ending a fit |
| Retain | Preserve source programs, assignments, product members and replay records | Which source population and dictionary can be used, retention policy |

These are related experiments on one graph substrate. The researcher chooses which search language to test. There is no autonomous choice among languages, discovery of parsing from raw text, learned memory budget, task router or unified learned policy for the five decisions.

### Evidence rules

Development runs, including false starts, have their own directories and source snapshots. The seven main campaigns have prespecified manifests and fresh seeds. All were frozen before inspecting the first main held-out scores. The unit of comparison is a fitted population, usually with 32–64 unseen worlds per test. Fits may share a seed across ablations or nested prefixes. Do not add those observations as independent samples. A new random world can reuse individual numbers or the same latent rule by chance. The numbers in sparse distractors and obsolete entries occupy different ranges, which the equality and traversal primitives cannot inspect by magnitude. The controlled text test uses disjoint name sets.

Unless qualified, numbers are percentages of all examples or fitted seeds, and an absent answer earns zero. Endpoint accuracy means matching the symbol. Reference and history requirements are stronger and specified per study. Costs are local observations under changing load, with no isolated core. Paired uncertainty ranges use the mean within-seed difference plus or minus 1.96 standard errors, unadjusted for multiple comparisons. Boundary scores on finite samples never imply certainty. Complete means exhaustive only within the stated finite language and objective. All controls use non-neural Rust mechanisms. I did not run a neural comparator. No result supports a claim of superiority over neural architectures.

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

## 3. Deciding which evidence to buy

An independent dense generator stores hidden transition tables. I retained each distinct primitive string among the shortest fitting macro programs. For each of eight candidate worlds I counted how many programs predicted each answer. Minimising the sum of squared counts maximises expected elimination under a uniform prior on these strings. The random control takes the first world of the same freshly generated menu. Neither ranker sees the hidden answer until it selects a world. Stop at zero or one candidate. The test uses new five-state worlds. Training has three possible states at each stage.

| Eight links, four initial answers, 48 fits, single-link dictionary | Exact recovery after at most 8 extra answers | After at most 12 | Mean answers actually used by 12 |
|---|---:|---:|---:|
| Random fresh world | 8.3 | 18.8 | 11.69 |
| Selected fresh world | 45.8 | 97.9 | 9.81 |
| Random six-state world | 75.0 | 93.8 | 8.38 |
| Selected six-state world | 100.0 | 100.0 | 5.71 |
| Random single transition edit | 0.0 | 0.0 | 12.00 |
| Selected single transition edit | 2.1 | 6.3 | 12.00 |
| Selected irrelevant reordering | 0.0 | 0.0 | 12.00 |

At zero extra answers the median pool contained 653.5 strings. Forced answer accuracy was 37.5% and exact program recovery zero. At twelve, selecting fresh ordinary worlds recovered 47/48 programs versus 9/48 for random and gave 99.4% versus 73.0% endpoint accuracy. Even for seven links and four initial demonstrations it recovered 64/64 versus 30/64. But asking about **richer worlds** can dominate ranking. The six-state random strategy beat the ordinary active one at eight questions. The wider generator and the right to request labels are additional information.

For the eight-link panel, a selected one-cell change altered the simulator's answer only 1.42 times on average in twelve attempts, versus 0.40 for random edits. Most edited transitions had no visible effect at the terminal. The sham left the entire candidate set intact. General counterfactual usefulness cannot be inferred from the mere availability of interventions.

The common setup took a median 69 ms. Ordinary active queries took 376 ms and 9,256 candidate–world comparisons versus 353 ms and 1,785 for random, excluding menu generation and initial packing. The active implementation batches the cases. This gain is in labels, with more predictions per label. A separate compressed dictionary omitted the true eight-link program in two of 48 fits. Both ended as wrong singletons with active ordinary queries. The search cannot recover an explanation already excluded from its pool.

**A work ceiling reverses the answer comparison.** In a secondary audit I took the last already scored checkpoint within a common limit of 8, 12 or 24 predictions per initial candidate, retaining the twelve-label ceiling. On ordinary eight-link worlds at the middle limit, active selection could afford 3.31 labels on average and got 61.85% of test answers right. Random could afford 11.69 labels and got 72.96%. Exact program recovery was 20.83% versus 18.75%. With the tightest limit active could ask only once and recovered no exact programs. The loosest limit preserved the original 97.92% versus 18.75% result. These are common ceilings on logical comparisons, not exact wall-time matches. They use existing checkpoints and do not interpolate outcomes. See tables/work.csv.

## 4. Learning the meaning of arbitrary command symbols

An input contains one marked cue sequence, a query and anonymous transition records. Four symbols do something and a fifth is irrelevant. Nothing in the cue names reveals which is which. The researcher supplies a single shared action per type and an ordered fold in either direction. Training sequences contain two to four effective commands plus a distractor. One ordered pair is forbidden. Tests force that pair, double the number of possible states from three to six, and use new records. Layouts use relative offsets, row ends or row ends in reversed record chronology. They are matched on seeds, so their nearly identical outcomes are correlated.

The learner enumerates identity and 1,110 walks up to length three. For every output label it computes reachable intermediate references, removes actions without a path from the start to any correctly labelled occurrence, and intersects domains for repeated symbols. It branches on the smallest remaining domain, rechecks complete assignments, then ranks by primitive length. The solver has a 256-state cap per direction and 12 propagation passes per state. A search cut can leave plausible models unseen. Even with complete search, shortest is a supplied simplicity prior.

| Demonstrations | Relative, answer | Row ends, answer | Reversed records, answer |
|---:|---:|---:|---:|
| 4 | 40.0 | 29.4 | 50.3 |
| 8 | 88.6 | 87.9 | 96.5 |
| 12 | 98.8 | 98.8 | 99.8 |
| 16 | 99.84 | 99.84 | 99.84 |

Each entry averages 96 populations, with 32 tests per fit. The 16-example model matched the ordered sequence of changed references on 99.80% of withheld-pair tests. On eight to twelve effective commands with two irrelevant cues it scored 99.41% for answers and 99.15% for references. Exact sequence memorisation had zero coverage. A counted reference transition is a change in occurrence at a fold boundary. The separate action match concatenates the chosen primitive operations, so it cannot by itself prove correct segmentation.

**A concrete fit.** In standard-induction seed 150000 the learner retained a forward fold, mapped symbol 308546 to identity and mapped 339136, 368595, 364104 and 170324 respectively to latest equal occurrence followed by two left moves, two right moves, one right move and one left move. This is the serialised model in runs/command/standard-induction.model. No demonstration of an individual command was given. In seed 150045 it incorrectly assigned the same action to two distinct cues. Six full assignments satisfied the observations. This one population accounted for all five withheld-pair answer errors, with 27/32 correct answers and 26/32 correct routes. Reversing enumeration separated the cues there, but reduced overall standard accuracy to 97.88%.

**How much is supplied?** Removing equality or displacing response labels by one occurrence yielded zero on all three layouts. Reducing the walk depth to two scored zero on the relative layout and 99.84% on both edge layouts. The forward-only feasibility check exhausted the search budget on every 16-example fit and scored 0%, 24.84% and 32.13%. That comparison demonstrates better pruning under the cap. It does not establish that forward inference is intrinsically impossible. On the 64-seed standard curriculum subset, one-link pretraining reached 99.76%, compressed pretraining 98.44%, substring frequency 1.56% and scrambled fragments 3.12%. The source-free solver was sufficient.

**Ambiguity and expense.** Standard search completed all 96 fits at 16 examples. Only 63 were unique. Neither edge layout had a unique program, despite high test accuracy. Two and one fits respectively hit the cap. Median remaining assignment counts were 1, 30 and 30. Standard median acquisition was 31 ms for a graph of 1,112 nodes, about 944,000 forward and reverse edge tests and two recursive states across the directions. A compact JSON encoding of the selected action dictionary, vocabulary and assignment took a median 126 bytes, excluding the executor and research ledger. Expanding to 11,111 choices raised median standard acquisition to 293 ms. Eighteen of 32 standard and all 64 edge-layout depth-four fits hit the cap. A high-scoring model is a poor certificate of identifiability.

**Causal test.** On 3,072 standard audit prompts the generator changed one instruction while keeping the observation rows byte-identical. The old and alternate correct terminal occurrences coincided 761 times. On the other 2,311 prompts, editing the cue and, separately, redirecting its producer's query reference each gave the correct before-and-after result with changed provenance on 2,305 cases. The actuation point and correct alternative reference came from the auditor. This establishes use of an internal result, not that the model independently proposed the repair. Removing that result made all 3,072 answers undefined. Changing an unused option preserved both result and provenance on every case. Each of five probes per prompt was rolled back and checked, including the other reference-map positions for producer edits.

**Boundary.** On the standard layout, flipping cue chronology gave 11.39%, swapping the meanings of two symbols without feedback 3.97%, and substituting a new symbol for the silent one zero. Alternating layouts inside a world gave 51.56%, 51.95% and 0.68% respectively from the three learned codebooks. A stable interface explains much of the apparent transfer. There is no learned context-dependent choice of representation here.

## 5. Discovering what to write

I generated anonymous events with five randomly permuted fields. A simulator moves whole containers independently of the query. In contrast, a candidate tracks one occurrence, representing where the queried object is now. A conditional list compares any two references among the previous state and five fields. It selects a reference on equality and falls through otherwise. The learner selects scan direction, a default and up to three arms by terminal answer accuracy. No demonstration marks a move or its participants. A single-register recurrence is supplied. The experiment learns its update structure. It does not discover the need for a persistent register or reconstruct the complete container state.

The four families are merging contents, exchanging two contents, rotating three and exchanging only when the last two latent fields differ. Each fit gets 32 labelled examples, normally with six events, with six possible positions. The short condition instead gets two events per example from separate draws. All are tested on 32 events, nine positions, 64 unseen episodes and 64 fitted populations. A history match requires the right direction and the right occurrence at every step, even when the same value appears elsewhere.

| Exact history on long tests | Merge | Exchange | Cycle | Conditional exchange |
|---|---:|---:|---:|---:|
| Random parents | 45.5 | 5.7 | 0.0 | 1.1 |
| Greedy | 35.9 | 9.4 | 3.1 | 4.7 |
| Beam | 100.0 | 75.0 | 20.3 | 20.7 |
| Beam merging equal training outputs | 57.8 | 42.2 | 15.6 | 12.7 |
| Beam allowing all insertion sites | 100.0 | 75.0 | 18.8 | 61.8 |
| Short examples | 98.4 | 100.0 | 98.4 | 22.0 |
| Short and all insertion sites | 98.4 | 100.0 | 98.4 | 65.9 |
| Reuse a separately acquired exchange | — | — | 2.0 | 100.0 |

**Shorter evidence can teach longer computation.** For cycles, shortening demonstrations kept the median number of candidate rules at 1,632 and reduced median acquisition from 1,004 to 221 ms. Beam training accuracy rose from 54.1% to 99.5%. The short plus insertion contrast against standard beam gained 78.1 history points, approximate paired range 67.9–88.3. The short-only cycle result fell to 71.9% with 12 labelled examples. Shortening alone barely helped conditional exchange. Inserting guards at all sites used 3,252 proposals, twice the beam count. Adding short evidence here gave only 4.0 points over insertion alone, range −13.9 to 21.9. Each family imposes a different constraint on search.

**A positive and a negative transfer test.** Starting with an independently acquired exchange in the same layout and allowing one outer guard solved all conditional exchanges. With a permuted source layout answer accuracy fell to 21.7%, compared with 100% aligned. Fitting the aligned source cost a median 147 ms, then the target used 91 candidates and 47 ms. This requires 32 extra source labels. An outer exception happens to be exactly the change needed. On cycles the same reuse restriction gave only 12.3% answers and 2.0% histories. The source was chosen by the researcher. No policy learned where to reuse it.

Keeping the original exchange program gave 100% on fresh old-family tests. Overwriting it with the conditional program gave 13.35%, and with the attempted cycle program 12.18%. Separate retention here means saving two executable programs. It says nothing about autonomously selecting between them or preserving both in one updated hypothesis.

**Causal and replay controls.** I rewired one field at the first, middle or final displayed record and reran the independent simulator. Under the short insertion arm the exchange program produced both correct occurrence references on 4,181/4,181 affected queries. For cycles it did so on 4,066/4,120, and also moved on 12 irrelevant edits. Conditional exchange with the aligned source got 2,086/2,086, without moving on irrelevant edits. Those edits are at the actual address dependencies. The oracle specifies the intervention locations.

A linear chain and a balanced composition tree gave identical complete maps after edits, compared with independent cold rewiring. On the conditional reuse arm median within-seed mean work fell from 19.2 to 8 operations, with measured time about 1.17 to 0.59 ms. This follows from associative composition of total transition maps. Such a map evaluates every possible incoming reference. Its cost can easily exceed a single sequential walk. The result concerns editing a stored graph.

**Language failure.** The same learner saw five-word clauses, a marked initial name, and no actor tags. With names disjoint from training it got 91.5% answers and 90.6% histories. Changing words at fixed slots gave the same scores. Swapping the participants gave 91.8% answers, a weak control because exchange is symmetric. Moving one participant to another slot reduced accuracy to 9.62% and histories to 0.02%. Moving both gave 10.33% and 0.02%. Always returning the starting name scored 11.04%. The learned relation depended on positions. This provides no evidence of learning the meaning of the English words.

## 6. Equal pasts, incompatible futures

This is the strongest evidence for distinguishing computational equivalence from referential equivalence. An anonymous operator determines how to move a value through a record with three participating fields. The simulator uses two simultaneous directed moves, first field to second and second to third, after a hidden role permutation. If the sources coincide, a hidden priority determines which move wins. Training keeps the fields distinct. Flipping every priority produces identical observations and training labels. Both simulators see exactly the same contrast scene, but their correct outputs differ. **Any deterministic forced choice with no further information can average at most 50% on the paired contrasts.** More of the same training distribution cannot resolve this.

The learner gets a marked operator channel, cardinality, state register, order and three candidate fields. It gets neither the permutation nor the priority bits. It constructs all 2,404 decision lists of zero to two equality tests per operator, with arbitrary compared slots, destinations and defaults. On four-event training batches these became 148 classes of distinct complete occurrence maps. A time-indexed version of the same domain solver found one tuple of classes in all 96 three-operator fits with 48 demonstrations. Within each tuple, two syntactic alternatives per operator gave eight compatible programs. All matched all training labels. The one-guard control returned no solution on 32 fits.

All eight programs agreed with the correct history on novel ten-event episodes with the withheld ordered pair and distinct fields. Before further feedback, forced accuracy was 91.1% with naturally occurring collisions, yet just 48.3% on deliberate conflicts. All sets contained both twin answers and none unanimously resolved a conflict. Arbitrarily collapsing each class would have claimed unanimous support on every such example.

| Deliberate conflicts, 96 matched fits | No new answers | Three | Eight | Twelve |
|---|---:|---:|---:|---:|
| Keep all and query the best predicted split | 48.3 | 86.8 | 99.7 | 100.0 |
| Keep all and favour the most repeated fields | 48.3 | 59.7 | 76.4 | 84.0 |
| Keep all and query at random | 48.3 | 53.1 | 61.5 | 69.8 |
| Ask only about distinct fields | 48.3 | 48.3 | 48.3 | 48.3 |

The median first singleton arrived at four selected questions. The explicit arm kept asking to twelve. At twelve its advantage over the duplicate-count heuristic was 16.0 points, approximate range 11.8–20.2. The same model then got all tested new mixed-collision histories right. This requires an informative menu and an oracle response. The graph cannot manufacture the missing bit.

**Same evidence, early commitment.** Give the collapsed learner the exact selected questions and responses up to its first contradiction. With no mechanism to recover lost candidates, 87 of 96 sets became empty by twelve. Total correct was 9.38%, or 9/96 surviving fits. This is a test of irreversible collapse. A learner permitted to refit from scratch could recover. With only 12 initial demonstrations ten of 48 searches or expansions reached a cap, and nine fits ended empty. Final long mixed accuracy was 81.25% on that smaller panel. The result at 48 demonstrations cannot simply be extrapolated downwards.

### Sharing work without deleting hypotheses

For each satisfying class tuple retain the product of its member lists. These products are disjoint. On a new scene, partition each axis according to that operator's **whole reference maps at its actual uses**. Execute one representative per resulting cell and weight its answer by the cell's cardinality. After an answer, retain the compatible cells and merge rectangles differing on just one axis. Never merge based on a matching answer alone. This is exact for the supplied fixed operator channel and deterministic maps. If an operator's choice depends on the execution path, the partition needs a new proof.

| Operators | Initial dictionaries per fit | Scored scenes across fits | Explicit dictionary–scene pairs | Representative executions | Packed seconds | Fully batched seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 8 | 576 | 4,608 | 1,171 | 0.362 | 0.067 |
| 6 | 64 | 576 | 36,864 | 1,235 | 0.726 | 0.461 |
| 9 | 512 | 864 | 442,368 | 1,936 | 1.100 | 4.146 |
| 12 | 4,096 | 1,152 | 4,718,592 | 2,775 | 1.499 | 38.150 |

Counts are for all fitted populations at zero additional labels, once per scene. Timing is the sum over the first four populations per size on the same three test families. Packed time includes rebuilding the partitions. Full enumeration batches all scenes and runs dictionaries in blocks of 16. Every checked histogram of payload, final occurrence and history-correctness flag agreed across 720 scenes. An intermediate baseline splitting only by presence of an operator agreed wherever affordable, missing two scenes at the largest size because of its 512-cell cap. The packed method refused none. On small pools the graph construction overhead outweighed the saved executions. At 4,096 candidates the measured ratio was about 25 times. It is specific to this highly factorable family, hardware, batching and noise.

The training-time audit compared complete menu histograms, selected index and surviving program identities against enumeration on 1,279 rounds with at most 128 candidates. All passed. It did not exhaustively audit larger intermediate sets after every answer. At twelve operators, before observing responses there were 4,096 alternatives per fit even though the explicit expansion cap was 512. This is a hypothetical expansion overrun. The class search completed in all 16 fits. After up to 24 selected responses the mean remaining count was 2.19 and forced conflict accuracy 96.9%, versus 824 and 63.0% random. Correct unanimous answers covered 93.2% and 21.9% respectively. Do not turn the residual uncertainty into certainty. There are only six role permutations, reused above six operators. Products can still expand exponentially if many axes behave differently at once. This method is implemented in the experimental Rust search layer, without a production Knotrail format change.

### Stress test of the apparent speedup

The following three experiments were designed **after** the primary results. They change execution and verification only. The same 4,096 frozen assignments and four original timing seeds enter each test. All numerical comparisons are within this artificial family. No response changed the acquired dictionaries.

I gave every operator a conflicting input. In the first case the query could never reach those conflicts. In the second it could follow them until taking an exit, after which the other conflicts were unreachable. In the third all actor payloads were equal. Choosing either destination produced the same value but a different occurrence. For each new input I tested three ways to group programs.

* The original method compares operations as whole maps. A second compares them only at the union of possibly reachable references at each step, ignoring some repeated-use constraints in this scheduling calculation.
* The third runs one candidate from an unresolved product through the original graph and reads its entire trajectory. At each step split off the choices that would cause the first difference at that incoming reference. Each rejected product gets its own later execution. The remaining choices necessarily follow the representative by induction. No future execution inherits these equivalences.

| Twelve simultaneous conflicts | Distinct answers | Distinct histories | Whole maps | Reachable inputs | First divergence |
|---|---:|---:|---:|---:|---:|
| Unreachable | 1 | 1 | Over cap | 1 | 1 |
| One possible exit per step | 13 | 13 | Over cap | Over cap | 13 |
| Equal payloads | 1 | 4,096 | Over cap | Over cap | Over cap |

The last three columns count required executions where the 512-cell cap permitted completion. Across 132 stress and mixed scenes the methods refused 24, 16 and 8 respectively. Every completed method matched **each individual program's entire reference path**, final occurrence and payload. On the 48 mixed scenes with repeated operators, the three methods used 369, 74 and 69 representatives and took 556, 329 and 368 ms. The fewest executions did not give the fastest result. At twelve equal-payload conflicts the first-divergence approach spent 1.22 seconds trying and failing across four inputs, compared with about 11 ms to reject the product before execution. See [design and correction](FRONTIER.md) and [all cases](tables/frontier.csv).

**Failed first comparison.** I passed scenes of 12 and 16 events together to the explicit baseline. It built a graph for the first length and silently omitted the last four steps of the longer inputs. The first mismatch retained the same payload, final occurrence and history flag. Comparing the actual trajectories caught it. I discarded those results, preserved the failure in runs/frontier, separated the batches, and added assertions and a regression test. The checked build in runs/frontier-fixed refitted and rescored **all** 256 original joint specifications, reproducing all 31,008 scores outside timing. Original batches were homogeneous. The original snapshots still require this precondition.

### Keeping the past while sharing the future

There is a stronger form of sharing. Two programs can have different pasts and still require the same remaining computation. I added a temporary typed graph value in the separate [fold experiment](FOLD.md). One Knotrail operation per event reads the previous layer, the fixed instruction sequence and the existing learned action maps. Within a layer, alternatives can share the next step when they have the **same occurrence** and the **same remaining restrictions on rule choices**. Each incoming edge records its predecessor and the set of choices producing that transition. Every layer remains readable. Looking only at the final state would lose this evidence.

The key decision is when to stop carrying a constraint forward. If an operator occurs again, its earlier choice may constrain the next use. After its last use the constraint can leave the forward state. The old edge still records it. This is a supplied scheduling rule. It uses the future instruction sequence, so it assumes the full input is present. The algorithm has no licence to discard a restriction merely because the current value is unchanged.

**Why the count stays exact.** Start with one finite product of independent admissible action sets. At a given reference the outgoing choice sets partition the currently allowed choices for that operator. Multiply the prefix count by the fraction in each set. Every free choice on a live axis has the same number of completions inside this product. After a merge, the remaining domains match exactly, so adding counts preserves that invariant. The incoming choices stay disjoint by provenance. A particular original assignment selects one edge at every stage. These are counts of possible programs, not independent votes for an answer.

| Equal actors in every event | Different histories | Max states in one layer | Total states | Edges retaining choices | Bytes in layer values |
|---|---:|---:|---:|---:|---:|
| Use each operator once | 4,096 | 2 | 25 | 46 | 8,008 |
| Repeat each immediately | 4,096 | 2 | 49 | 70 | 15,688 |
| Use all twelve, then repeat them in order | 4,096 | 4,096 | 16,381 | 20,474 | 2,724,200 |

The last two cases contain the same operators, each used twice. **How long choices remain relevant** accounts for the difference. With delayed repeats, each earlier choice is needed later and the peak doubled with each additional conflicting operator. With immediate repeats it never exceeded two. These counts describe entries inside graph values. The first row used 317 Knotrail nodes including the underlying operation maps, the other rows 617. Byte counts cover the stored layer values and vector capacities. They exclude observation storage, model data, other graph nodes and scratch space.

At 512 states per layer, preserving every past constraint in the forward key refused 24 of 188 scenes. Releasing at last use refused eight. At a limit of 4,096 the latter completed every scene. Every one of the **770,048 program–scene pairs** had a unique matching route through the recorded edges, verified at every step against explicit execution. Every intermediate multiplicity also matched. Both passes agreed. A limit on states per layer and a limit on complete trajectories are different budgets.

With the larger cap, constructing and executing these shared graphs took 0.977 seconds in total, then explicit identity and multiplicity checks took 0.184 seconds given the reference results. The explicit batched runner took 65.80 seconds to generate those reference results. Repeated times were 0.968, 0.167 and 62.90 seconds. Peak RSS for the first combined process was 111.9 MiB. The explicit path constructs per-program output vectors. The shared path returns a graph that the verifier traverses using program identities. Timings exclude file parsing, product expansion and unrelated audit overhead. These implementations produce different forms of output, so these measurements do not give an intrinsic speed ratio for arbitrary workloads. [All measurements](tables/fold.csv) include resource refusals.

### A later edit changes what an earlier step must retain

I replaced the operator at position two, six or twelve by the first operator. An internal Knotrail probe changed the cue map. A separately rebuilt input changed the corresponding observation. I checked every layer against cold execution and every program against the actual reference trajectory of the explicit graph. For each family and seed a fourth probe changed an unselected operation map as a negative control.

On the equal-payload cases, changing the sixth instruction altered **9,216 of 16,384 histories** across four seeds. All final answers and final references stayed fixed. The number of distinct histories per scene fell from 4,096 to 2,048 because a choice now had to recur. The first graph layer retained that choice again, before any observed path differed. On the exit cases, the same edit changed 320 histories and 256 payloads. On unreachable conflicts it changed no history. None of twelve unused-map interventions changed a witness. All 48 probes restored all 13 layer values and their provenance, including the initial state. The cue probes ran 12 operations on a 317-node graph. This is an operation count, not a matched timing comparison. See [protocol](REVISIT.md) and [records](tables/revisit.csv).

This result is the strongest case here for an architectural primitive. It requires access to the complete instruction order, a deterministic single-reference state and a known finite product. It does not apply directly to self-modifying control, hidden dependencies or open-ended streams. A dynamic change to a future use must invalidate the earlier decision to release its constraint. The experiment makes that dependency explicit and pays for it with edges to future cues.

### Replication on the remaining dictionaries

After these tests I froze a separate [replication protocol](EXTENDED.md) covering all twelve remaining dictionaries in this series. I increased only the explicit audit allowance in copies of their tickets, from zero to 4,096, and verified that every other byte stayed unchanged. I reran in reverse measurement order on the older dependency. All 1,692 layer records and 144 probe records matched outside clocks.

* Every additional dictionary needed at most two simultaneous states in the full adjacent-repeat case and 4,096 in the delayed-repeat case. With the wide allowance all 2,310,144 additional program–scene comparisons passed. At 512 states, the last-use rule still refused 24 of 564 scenes. Carrying all restrictions refused 72.
* With the sixth-instruction edit in the equal-payload case, 31,744 of 49,152 additional histories changed while no final occurrence or payload did. All 1,872 layer restorations passed. The combined two panels checked 3,080,192 program–scene pairs and 192 interventions on 16 fitted dictionaries. These are repeated measurements within programs. They are not millions of independent tasks. [Replication output](runs/extended/execute.log).
* To check the state update outside the learned grammar, I tested every three-step schedule over two binary choices with arbitrary total maps on two addresses, including all 32,768 combinations of schedules and maps. I also sampled 10,000 schedules with varying numbers of alternatives. Comparing the stored route and count against direct lookup for each assignment gave 786,432 exhaustive and 5,200,382 sampled step checks with no disagreement under either retention rule. This last check tests the Rust operation in isolation, without graph scheduling or fitting. [Test code](runs/layer-property/src/graph/layers/differential.rs) and [results](runs/layer-property/tests.log).

## 7. Removing the marked symbol channel

The most informative representation test gave the learner a starting occurrence and one flat stream of opaque tokens. The data generator interleaves four-token fragments with random-length gaps. Two names flank two other tokens. One of the middle tokens can cause a change in the tracked state. The other accompanies it. Which side is active, update direction and global chronology vary. There are no clause boundaries or marked triggers in the learner's input.

There is still a major prior. Names and gap material are fresh between examples. The learner considers only types repeated in at least two demonstrations as potential controllers. Unknown types do nothing. It scans in one direction with a radius-two window, two padding tokens at each end and one state reference. The permitted actions per type are identity, five writes and twenty equality-guarded writes. The search ranks identity at zero cost, a write at one and a guard plus write at two. It prunes a branch only if its minimum achievable cost exceeds an existing fit. This changes the search objective to finding all minimum-cost explanations within the budget.

In the main comparison, 64 seeds per condition, the 32 demonstrations have the **same hidden events and terminal labels**. Only the number of demonstrations in which the partner is independently sampled changes. The initial test always keeps the usual pairing. The next breaks it on unseen sequences, including a withheld ordered pair. The long version uses ten fragments and doubles the pool of names. Every row in this table fitted the demonstrations and got 100% of the paired endpoints and final occurrence identities.

| Demonstrations with independently sampled companion | Correct complete rule, % of fits | Paired exact history | Broken-pair answer | Broken-pair history | Long broken-pair history |
|---:|---:|---:|---:|---:|---:|
| 0 | 14.1 | 51.5 | 67.7 | 42.8 | 41.1 |
| 2 | 46.9 | 74.0 | 85.5 | 68.8 | 67.3 |
| 8 | 92.2 | 96.3 | 98.5 | 95.7 | 95.6 |
| 16 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 32 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

All 64 fixed-pair fits had exactly eight shortest candidates, including the intended one. Which occurrence triggers a write matters even when every terminal reference is correct. Eight varied demonstrations improved unseen broken-pair histories by 52.9 points, approximate paired range 45.4–60.3. At 16, six fits still admitted a tie. Perfect forced choice did not imply uniqueness. At 32 all 64 minima were unique. Reversing enumeration at 32 retained perfect recovery. With a radius of one there was no fitting solution on the tested panels.

For example, in vary-16 seed 540000 the learner scans forward. Its six repeated types include three identities. At token 218940673 it compares the tracked symbol to the occurrence two places to its left and if equal writes a reference one place to its right. The other two nontrivial controllers learned offsets (+1, −2) and (+2, −1). The action and its triggering token are inspectable in the saved model, with no per-answer lookup table.

**Intervention.** Replacing every true key by a new inert type changed 1,915 of the 3,072 correct answers. The fixed-pair learners got both endpoints correct in just 779 of those changed cases. With 16 varied demonstrations they got all 1,915. Making the companions unfamiliar left the latter at 100%. Swapping the two middle positions instead gave 31.84% answers and 16.70% histories, compared with 37.66% answers for leaving the state alone. The learned generalisation is local and position-dependent.

**Cost and failure log.** At zero variation the median selected rule vector and vocabulary occupied 167 bytes as compact JSON. On 16 matched confirmation seeds, cost pruning took a median 123 ms and about 606 recursive states, with no cuts. Unpruned enumeration took 571 ms, hit the cap in every one and missed potential shortest witnesses. On 32 varied demonstrations both completed, with median times of 24 and 230 ms respectively. The initial development implementation tried to read an input before declaring it, producing a graph cycle. A second pilot exposed extensive enumeration of inert rules. Only the prospectively frozen corrected search supplies this table.

### Independent construction of equal-value cases

I checked a prediction the original generator never asked about. Its two actors are distinct. What should happen when they carry the same value? One convention writes the new occurrence, the other keeps the old reference. Every original demonstration is identical under the two conventions. The answer symbol cannot tell them apart on self-moves either.

The [supplemental equality audit](EQUALITY.md) uses a separate truth table for one fragment, instantiated from the saved layout and token assignments. It bypasses the scene generator and history simulator. It tries three keys or an unknown, three companions or an unknown, and all five equality patterns among two actors and the input. That gives 80 cases. Twelve have a key and a query equal to both actors. This is an independent construction by the same researcher.

| Condition | Programs passing all 80 histories | Correct payload on self-moves | Correct history if writing fresh | Correct history if keeping old |
|---|---:|---:|---:|---:|
| Fixed partners | 9/64 | 768/768 | 363/768 | 232/768 |
| 16 varied demonstrations | 64/64 | 768/768 | 768/768 | 0/768 |
| Three selected edits in the next study | 94/96 | 1,152/1,152 | 1,152/1,152 | 0/1,152 |
| Three random edits | 21/96 | 1,148/1,152 | 639/1,152 | 295/1,152 |

A model can fail both history tests by writing at the wrong time. In all 40,960 single-fragment cases, substituting false label, history and twin metadata while reversing batch order left every produced payload and intermediate reference unchanged after accounting for the lane offset. Those interventions help rule out a direct dependency on scoring metadata in this interpreter. Both original and altered passes were repeated. [Full counts](tables/equality.csv) include the weak models.

**What follows by composition.** In these panels the number of programs passing every local history equalled the number matching the full specified action shape and direction. For the latter programs we can go further than a sample. Start at the query. Each inert token leaves the incoming reference intact. At a key the guard reads the designated actor within two positions. If its value matches the incoming value it writes the other actor's exact occurrence, even for equal actors. Otherwise it preserves the incoming occurrence. Thus a correct incoming reference becomes the specified outgoing reference. Repeating this argument in the chosen order yields the full trajectory. This extends to arbitrary permitted lengths and unseen names within bounds, provided all other tokens are inert, fragment layouts are unchanged and the fresh-occurrence convention is intended. The same argument covers a union of disjoint controllers under one common order. The grammar forces a particular answer to the unseen equality ambiguity. Only new evidence could establish which convention the environment intends.

## 8. Ask what would falsify the remaining explanation

### A bounded discovery and its failure

I fitted 96 fresh unsegmented populations with perfectly paired triggers. There was no new grammar or semantic cue. Each training occurrence of an eligible type could be masked by substituting an unfamiliar token. This gives 256 possible single edits. The environment supplies one terminal answer for each selected edit. Each shortest program predicts an answer for every edit. The first survivor makes forced predictions. The unedited demonstrations are replayed for every initial candidate.

After three selected responses **94/96 fits recovered the exact hidden controllers, direction and writes**, against 21 random, 23 rotating through token types and 46 targeting changes predicted by the first survivor. The difference against random was 76.0 points, approximate range 67.5–84.6. On longer unseen strings the three-response active arm scored 98.9% answers and 98.1% exact histories, against 67.8% and 47.5% random. Original demonstration accuracy was 100% for both. The right to ask a truthful environment is essential.

There were no search cuts. Seeds 660011 and 660046 rejected the true rule at the **cost criterion**. Their shortest programs cost five, including an unconditional write. The intended three guarded writes cost six. The cheaper programs fitted all demonstrations. Even the best retained candidate failed 15 and 10 respectively of the 256 possible single edits. Asking a perfect question cannot recover a deleted program. These examples motivate delayed pruning or reopening search when feedback contradicts all survivors.

### Why three questions often suffice

A post-fit Rust audit inspected every eligible edit without giving its answer back to the learner. For 95 populations there were eight competing minimum programs and exactly six informative change patterns. Each pattern splits the eight four against four. Each has its complement. Apart from complement pairs, two patterns split the candidates into four equal groups. These checks describe the initial answers and do not require knowledge of the causal law. Across all 96 fits a median 206 of 256 edits changed no candidate's prediction.

This is a small, structured identification problem. With eight alternatives and binary responses, fewer than three questions cannot distinguish every alternative. When the three underlying choices are independently accessible, three balanced questions attain that limit. One of the 95 regular-looking sets still lacked the true controller. The exceptional 12-candidate set also lacked it. Reaching one survivor is a statement about the model pool.

### The counterexample to stopping

I changed the hidden law while holding every unedited training string and answer fixed. In one world both paired tokens are required. In another, either suffices. In a third, only one of the three controllers requires its companion. For each alternative law, none of the shortest retained candidates agreed with all 256 possible edits in any population. This does not exclude longer programs. In the local-exception world standard selection reached one candidate on every seed after three questions and achieved 96.0% on sampled new single edits. Every one of these singleton commitments had a counterexample.

Before eliminating any program, store for each edit a bit vector recording which models would change their original answer. First prefer a balanced split of the **current** pool. Break ties by preferring a nonempty change vector that has not been tested, using the **original** pool. This can propose a contradiction after current disagreement has vanished. The table counts detected inconsistencies, meaning the last candidate was eliminated. Higher is better only in the deliberately misspecified columns.

| Policy, up to six labels | Both required | Either sufficient | One local exception |
|---|---:|---:|---:|
| Random | 7/96 | 7/96 | 2/96 |
| Rotate token types | 14/96 | 14/96 | 6/96 |
| Target first survivor's predicted change | 2/96 | 96/96 | 2/96 |
| Split current candidates only | 2/96 | 2/96 | 0/96 |
| Maximise minimum distance to prior change vectors | 96/96 | 96/96 | 54/96 |
| Maximise maximum distance | 96/96 | 96/96 | 41/96 |
| Prefer any new nonempty change vector | 96/96 | 96/96 | 95/96 |

At eight labels the last rule had detected all local exceptions. On ordinary data the same rule emptied one pool by six and still trusted another wrong singleton after twelve. A new change pattern helps challenge certainty. It does not repair the hypothesis class, prove correctness or handle noisy teachers. In particular, novelty treats different edits with the same effect vector as interchangeable for prioritisation. A real environmental exception may distinguish them.

**Multiple changes.** The supplemental audit applied all 28 pairs of masks to each of twelve fresh strings per population. Neither the labels nor the outcomes affected acquisition. After three ordinary active answers the saved programs reproduced 99.76% of double-mask endpoints and 99.22% of histories over 32,256 cases. On the local exception, standard active at four labels scored 92.42% on those endpoints despite the universal existence of a single-mask contradiction. Replacing both tokens in one fragment often suppresses the distinction. These worlds share the same local layout and unknown-token convention.

**Expense.** A median initial fit took 168 ms. The batched edit table and replay checks cost 156 ms and evaluated 2,048 program–edit pairs through 1,384 edit-graph nodes. Median selection and response processing over twelve ordinary queries was 186 microseconds for novelty and 152 for the current-split arm. Random used the common table for comparison but could have evaluated far fewer predictions. The experimental gain is label efficiency and detection of missing explanations. The current implementation has no evidence of end-to-end computational savings over cheap random querying.

### A narrower exception defeats the test

In a further audit I kept each ordinary transcript fixed. Imagine that a companion is required only for one particular token type at one particular time. Until the first divergent label, the alternative teacher and ordinary teacher must elicit exactly the same queries. The first divergence occurs precisely when the transcript masks a necessary companion in that context. Rust checked this prefix argument against every saved teacher and query policy. I counted contexts touched, giving equal weight within each population to contexts with at least one possible witness, then equal weight to each of the 96 populations.

| Chance of encountering a distinguishing answer | Entire type | Type and time | Type and previous key | Single occurrence |
|---|---:|---:|---:|---:|
| Random, 6 queries | 19.4 | 6.0 | 6.2 | 2.3 |
| Current split, 6 | 51.4 | 16.0 | 16.8 | 6.3 |
| Maximum minimum distance, 6 | 80.2 | 24.7 | 26.1 | 9.8 |
| New nonempty change, 6 | 99.3 | 30.6 | 32.3 | 12.1 |
| New nonempty change, 12 | 99.7 | 31.6 | 33.5 | 12.7 |

The menu had a median 3 observable types, 10 type–time combinations, 9 type–predecessor combinations and 25 individually sensitive occurrences. Among all 12 type–time combinations, including those without a possible witness, the six-question novelty result was 24.8%. Among just the 94 fits containing the true rule, coverage conditional on observability was 100% across whole types and 30.8% across type–time combinations. This measures **encounter**, a prerequisite for distinguishing the teachers. It does not require that the learner recognise or correctly explain the discrepancy. An answer can differ from ordinary and still be compatible with another surviving program. That explains the apparent discrepancy with the empty-set results above. Signature diversity quickly saturates when the retained explanations all ignore the same context. See [design](CONTEXT.md) and [all policies](tables/context.csv).

## 9. Can independently learned programs work together?

This is a **supplemental evaluation of frozen models**. The main stream experiment gave an earlier computation as a starting point for a new fit. Here there are no target demonstrations. I took the first plain model from every flat-stream fit. For each variation level, split the 64 source dictionaries into equal blocks and zip them to create groups of two, four or eight. Keep the token identities disjoint. Concatenate the learned token–action entries and use the first learner's scan direction. A fresh generator interleaves the sources equally in 16-fragment streams with five names. An update from one source can become the starting point of a later update by another.

The researcher supplied the union operation, which sources to include, a single register and the convention that **the first world's chronological order applies to everyone**. The other sources' reading directions are discarded. A learned entry contains a local reference transformation, so it can run under this new global order. The data contain no source tags, and no further labels enter the union. This tests an interface between acquired computations. It provides no evidence that a learner can choose the right interface, scope or combination unaided.

| Sources | Groups | Exact histories, fixed companions | 2 varied demos | 8 varied | 16 varied | 32 varied |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 32 | 16.02 | 45.83 | 92.38 | 100.00 | 100.00 |
| 4 | 16 | 10.16 | 40.76 | 91.41 | 100.00 | 100.00 |
| 8 | 8 | 10.16 | 34.90 | 88.54 | 100.00 | 100.00 |

Each group was tested on 48 new streams. All mixed tests in the 16-variation condition matched every state reference. With eight sources that includes **318 of 318** streams where one source acted on an earlier write by another. First source alone gave 26.8% endpoint accuracy. Keeping the other seven gave 83.6%. Removing the first dictionary and separately disabling its actions in the simulator changed 63 of 384 expected endpoints. Both predictions were correct on all 63. At two and four sources the corresponding affected counts were 861/861 and 252/252. Among eight-source groups learned with fixed companions, just 12/63 were correct before and after removal. The same underlying actors, laws and mixtures recur across curriculum levels. These are paired comparisons.

### Where combining programs destroys knowledge

* Reversing the eight-source simulator's time order while holding the model and observations fixed gave 25.8% answers. Collapsing the local vocabularies onto the same six symbols in sorted id order produced 233 conflicting entries against the first dictionary across the eight groups. Keeping the earliest action scored 18.5%, keeping the latest 23.4%. This is an artificial collision. It destroys information and the learner has no scope channel.
* The original models with 16 varied demonstrations answered every new native prompt correctly before combination. I tested each source on 12 new six-fragment prompts with its original time direction. Accuracy after combination fell from 87.1% at two sources to 71.9% at eight. In the latter case, sources agreeing with the inherited time direction retained 100%. The others retained only 45.5%. A merge can succeed on every new episode and damage the very components it reused.
* At eight sources the median combined dictionary occupied 1,088 bytes in compact JSON. A 48-world batch used 4,055 graph nodes and took a median 0.93 s in the 16-variation run. The equivalent 32-variation panel took 0.40 s under different machine load. First scoring and replay across all 280 group records used 519 and 216 wall seconds and 141 and 136 user CPU seconds respectively. The highest resident footprint was 289 MiB. All non-clock fields matched on replay.

The measured success depends on expressive local actions and compatible conventions. Every element of the mixed computation was fitted separately. No new policy emerged during combination. See [protocol](COMPOSITION.md), [group results](tables/composition.csv) and the Rust evaluator in runs/composition/src/flat/data/mix.rs.

## 10. Cost, verification and reproducibility

### What the work cost

The seven main campaigns had 64 groups of specifications. Counts below include repeated seeds, ablations, nested sample sizes and multiple evaluations of the same fit. Each row of scored output summarises a batch or condition. It is **not** an independent sample. In confirm, a model line usually represents one variant. A line in another campaign may contain many variants.

| Campaign | Specifications | Model records | Score records | Training wall s | Scoring wall s | Replay wall s | Max process MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Walks, repair and reuse | 1,280 | 11,872 | 30,192 | 1,710 | 676 | 784 | 33.8 |
| Command induction | 576 | 576 | 30,432 | 422 | 422 | 416 | 225.6 |
| Active walks | 352 | 352 | 16,896 | 1,361 | 77 | 69 | 34.9 |
| Anonymous events and clauses | 512 | 512 | 6,592 | 2,266 | 695 | 797 | 55.9 |
| Joint alternatives | 256 | 256 | 31,008 | 274 | 330 | 408 | 236.4 |
| Flat streams | 368 | 368 | 5,568 | 69 | 50 | 46 | 18.5 |
| Mask questions | 96 | 96 | 21,504 | 34 | 31 | 25 | 17.8 |
| **Sum or maximum** | **3,440** | **14,032** | **142,192** | **6,136** | **2,281** | **2,545** | **236.4** |

Summed user CPU seconds were 2,577, 1,283 and 1,342 for the same three stages. Wall measurements are per Rust process including startup, simulation and output. Training can include in-sample checks, source fits and active queries. Derived timing fields in the experiment sections count narrower operations. This table excludes pilots, compilation, orchestration, transport to the earlier dependency, reverse-order checks and supplemental audits. In particular the memory figure is a per-process maximum for the seven studies, not a machine-wide peak. See [resource table](tables/resources.csv) and the individual process receipts.

The largest obstacles are combinatorial. For P positions, a pair table can visit P² states per example pair. A dictionary with A actions and V types can represent A to the power V assignments, before chronology. A batch of complete transition maps stores a result per possible input occurrence for each retained operation. These costs do not vanish because an answer needs only one reference. The three most useful savings worked under different assumptions. Inverse reachability prunes infeasible paths when transitions are explicit. Partitioning alternative maps saves repeated executions when most operators agree in context. Incremental probing saves rebuilding unchanged dependencies after a local edit. None makes the remaining search generally tractable.

### Checks and remaining dependencies

* Each of the 142,192 main score records matched an evaluation from the same ticket in a fresh process after excluding timing fields. Repeated scoring does not retest the fit.
* Rebuilding the frozen source for each study against Knotrail 0.7.3 (ac37f0aa8511b4bf7d5967a2915cb42c0cbd51af) and refitting the first four specifications per group gave exact non-clock agreement on 256 specifications, 852 models, 672 extra fit records and 11,372 score records. Work counts and provenance fields were retained. The full original evidence and the subset check are logged in [check-core.log](runs/check-core.log).
* Refitting the 3,440 specifications in **reverse population order** reproduced all 14,032 model records and 11,872 additional search or repair records. Rescoring those models reproduced all 142,192 score records by seed. This checks unintended state across independent fits. The order of ablations inside each fit was unchanged. See [fit verification](runs/refit-verification.log) and [reverse scoring](runs/reverse-scoring.log).
* A second build in clean temporary folders reconstructed each original runner using only the archived source, published vendor export and cached registry packages. It repeated the 256-specification subset on 0.7.7. The three later sharing and intervention tests also rebuilt on 0.7.3. All 396, 564 and 48 respective supplemental records agreed outside clocks. See [clean builds](runs/clean-build.log). A clean copy regenerated all 26 CSV files byte for byte, including the paired effects and work ceilings. [Verification log](runs/complete-readback.log).
* The combined release runner passed 11 unit tests on each of the two dependency versions. The tests include comparison against small exhaustive domains and all subsets of a three-axis binary product. The main build passed formatting and strict Clippy checks. The repeat audit, finite packing comparisons, double masks and dictionary composition are supplementary. They did not alter the acquired models.
* The same researcher authored generators and solvers. Their representations and algorithms differ, but they share conventions and some infrastructure. This is a reproducible computation on one computer. It cannot rule out a common simulator error or demonstrate independent rediscovery by another researcher. A second execution on a different host, independently specified oracle and blind replication population remain desirable.

### Sensitivity to machine load

The [repeated timing check](tables/clocks.csv) compared identical operations, with no additional statistical samples. At 4,096 alternatives, the ratio of batched time to partitioned time was 25.45 in the main run, 27.00 on replay, 25.25 for the reverse refit and 25.39 on the older dependency. At eight alternatives the range was 0.18–0.22. The crossover between 64 and 512 persisted. For operation edits the reverse run used the same 5,067 versus 31,428 graph operations, with a 15.0-fold time ratio. The warm path was faster on 157 of 158 fitted populations with a matched comparison, in both orders. Timing sums over these repeated observations do not measure an end-to-end learner speedup.

### How to reproduce

Start in the folder containing this report. The [reproduction guide](REPRODUCE.md) documents the layout, dependencies, release commands, all seven studies, smoke checks and table generation. Hashes preserve a check on accidental modification. All sources, local Knotrail exports, manifests, learned model data, pilots and score-only additions remain in the archive. No historical or production checkpoint is needed.

To repeat the first masking fit and its 224 score records directly with Rust, run the following in a working copy. This example assumes registry packages are already cached.

```sh
set -eu
out=$(mktemp -d)
perl -e 'alarm 1800;exec @ARGV' cargo build --release --locked --offline -j 1
head -n 1 runs/quest/edit-0.spec > "$out/one.spec"
perl -e 'alarm 300;exec @ARGV' target/release/ug quest < "$out/one.spec" > "$out/one.model"
perl -e 'alarm 300;exec @ARGV' target/release/ug challenge < "$out/one.model" > "$out/one.eval"
wc -l "$out/one.eval"
```

This produced the expected 224 records. The new model and all its scores agreed with the archive outside the timing fields. The commands below verify the full evidence and locate two of the reported comparisons.

```sh
perl -e 'alarm 1200;exec @ARGV' python3 verify_evidence.py original edition fit evaluate
perl -e 'alarm 120;exec @ARGV' python3 show.py confirm 'right exact_trace' p=test g=dense-08-12
perl -e 'alarm 120;exec @ARGV' python3 show.py command 'hit refs' g=standard-induction p=novel m=infer
```

## 11. What I would change

### QLM

* **Address and Extend.** Evaluate one common interface for a result that can be used as the address of another computation. Preserve the exact occurrence, source relation, version, scope and read dependencies. A local action can move between tasks only when the receiving computation interprets the reference consistently. The dictionary experiment warrants a check for incompatible time directions before a merge.
* **Select and Commit.** A high-scoring endpoint and even a unique minimum are weak reasons to discard a witness. Keep the cost frontier, its untested alternatives and the budget that cut it. Distinguish a unanimous set, an arbitrary tie break, exhausted search, no explanation, and missing observations. A bounded search that runs out of budget should say so. A contradiction should identify the context and the last supporting assumptions.
* **Retain.** Store which earlier alternatives would have changed under each proposed intervention, with the label source and branch version. Record an unresolved dependency when a new answer is required. A replay of old answers alone misses history damage. Test old occurrence trajectories and control interventions too. Count one constraint once, irrespective of duplicate graph paths. Uniform weighting over syntactic witnesses in some of these experiments is a research convention and is vulnerable to duplicated descriptions.

Do not import any of the seven study-specific launch modes or grammars as production predictors. Before proposing engine work, test whether the shared QLM execution and selection contracts can already express the required references, alternatives and pending observations. The owner of the temporary exception here is Universal Graph Research. Discard the experimental implementation once equivalent behaviour is demonstrated through the shared contracts, or if the proposed shared mechanism fails on broader held-out families. Leave the original evidence archived.

### Knotrail

Test whether revision tracking can release a rule constraint when no later consumer can need it, while keeping predecessor choices addressable. In a stream with no known end, preserve an explicit pending dependency or a way to reopen the old state. A future use can change the earlier retention decision without changing a single earlier reference.

Test generic ways to group identical operation results **while retaining every dependency and witness**. Require explicit invalidation on revision, redirect and branch changes. A cache key that omits one of those dependencies can preserve the answer yet corrupt the next intervention. Provide a cheap way to record the number of actual operations, bytes held, restored state and provenance, alongside candidate counts. Use cold differential tests that inspect every relevant reference, including unchanged lanes and unsuccessful edits.

Benchmark the crossover between rebuilding a batch, sharing equivalent work and probing incrementally. Partition construction lost on small dictionaries and won on large factorable ones. Whole-map composition buys cheap re-editing at a substantial upfront memory cost. Those observations motivate generic profiling and experiments. They do not justify a specialised product solver in Knotrail. The existing versions executed the tests correctly without a runtime change.

### What this research establishes

| Claim | Assessment |
|---|---|
| Useful optimisation | Yes for local replay and factorable alternative sets, with explicit counterexamples at small scale. |
| Better acquisition method | Yes under particular ceilings on labels, search states or beam width. Gains can disappear under a limit on total predictions. |
| Reusable learned computation | Yes for anonymous reference walks, conditional updates and local dictionaries under compatible interfaces. Map composition itself was supplied. |
| Learned representation | Some evidence for discovering trigger identities, ordered references and useful intermediate actions. Representation families and state capacity were supplied. |
| General structural learning | Insufficient. The researcher still chose the language and search, and stable input geometry did much of the work. No evidence of autonomous acquisition of the five decisions together. |

The most portable finding is a design principle. **Share an execution when alternatives agree on this input. Preserve enough of each alternative to ask when they will disagree.** Treat an observation that contradicts them all as a reason to reopen the representation. The last step remains a hypothesis.

## 12. Experiments to run next

1. **Recover after a false commitment.** Freeze fresh generators with hidden exceptions dependent on context, wider windows and missing operands. Compare minimum-only retention, a bounded band of near-minimum programs, full refit and reopening only the disputed dependency. Include a learner that never receives a contradiction. Count true rules recovered, unresolved cases, false alarms, cost to recovery and history damage. Require improvement on a previously unseen exception family at equal total work.
2. **Learn scope and interface compatibility.** Interleave sources with overlapping tokens, changing chronology and several live references. Give only observational evidence for which context is active. Include identical-prefix twins that require different updates, plus cases with and without a diagnostic observation. A successful learner should keep incompatible explanations separate, request a useful observation or defer, and preserve the old sources. Compare against a disjoint dictionary union, separate storage with oracle routing, and a budget-matched fresh fit.
3. **Make the cost of questions realistic.** Remove the exhaustive menu. Give each learner the same proposal, simulation, memory and label budgets, and charge for rejected proposals. Test noisy, delayed and occasionally unanswerable feedback. Compare random questions, predicted sensitivity, current split, retained effects and context-conditioned effects. Measure calibration and false certainty after agreement. A policy that empties every pool under noise has failed.
4. **Withdraw the supplied structure one assumption at a time.** Start with variable actor spacing, repeated background vocabulary and self-moves. Then remove the fixed query and permit more than one independently changing object. Withhold structural families, layout templates and entire vocabularies. Include a small neural comparator as an external evaluation control if practical. Compare answer, history, edit and old-family scores before expanding to natural language.
5. **Obtain an independent replication.** Have the simulator and tests specified independently of search, with fresh seeds and blind layouts. Require equal behaviour across cold and incremental execution, enforce explicit treatment of interventions on dormant branches, and repeat architecture, information-loss, causal, dependency and resource reviews on any proposed integration. This report is a research result. It confers no production approval.
