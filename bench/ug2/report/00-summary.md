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

All work stayed in an isolated Rust research tree on frozen QLM and Knotrail sources. No agents were spawned, no production model was trained or changed, and nothing was submitted for release. [Reproduction guide](../README.md) · [Design](../DESIGN.md) · [Prior studies](../report/PRIOR.md) · [Run ledger](LEDGER.md) · [Measurement receipts](../tables/verified.csv)

## How to read the evidence

An **occurrence** is a specific position, even when another position holds the same symbol. A reference is a handle to that position. A program is a sequence or graph of operations that consumes references and returns other references, with missing as a possible value. A correct payload can hide a wrong reference. A correct reference can hide a fragile procedure. We therefore measured answers, exact references, selected intermediate positions and responses to interventions separately.

Synthetic data were generated independently for each declared split using deterministic seeds. All scores include missing programs unless a conditional denominator is explicitly given. Development populations determined settings. The confirmatory specifications and binaries were frozen before evaluation. Follow-up studies reuse some frozen models to ask new questions. They are identified separately from fresh acquisitions. Intervals quoted below are descriptive paired estimates across the indicated unit. Neither thousands of related rows nor several reuses of the same book constitute thousands of independent discoveries.

The protocols build on earlier QLM graph-native acquisition and composition work and the LARQL GRAPH, CONVERGE, CRACK and FORMAT findings. In particular, behaviour and mechanism can disagree. The new questions concern restoring a refuted explanation, growing the representation when restoration fails, preserving a future read, and using feedback available without an external oracle.
