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
