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
