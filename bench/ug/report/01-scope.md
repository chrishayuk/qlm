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
