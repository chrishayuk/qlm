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
