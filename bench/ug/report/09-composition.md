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
