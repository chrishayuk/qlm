## 6. Transferring and rewriting an acquired algorithm

### REMAP • discover both the source and the dictionary

In each new environment, train the same empty-start editor on 120 symbolic and 120 language examples. Keep the graphs after three and six passes from each population, including imperfect graphs. The new input has four globally permuted channels, new symbol IDs and an independent reallocation of every node in every scene. Within an environment the correspondence is stable. The learner receives the four executable histories as an unlabelled collection. It has no paired examples or dictionary.

Abstract each distinct literal in each program into a variable. Try a program and permutation. Unknown equalities initially fail. If an execution gives the wrong answer, any successful extension of its current bindings must change one of the **unbound comparisons it actually visited**. Otherwise every decision on that same trace remains the same. Branch by binding the compared variable to the value it encountered. Enforce a partial one-to-one mapping. This first-difference argument justifies pruning under a fixed program and permutation. It does not guarantee a fit, uniqueness or correspondence across changing environments. Stop at a fit or 8,000 calls. Each selected binding is checked against the full Knotrail deployment.

| Target, 24 environments | 2 examples | 4 | 8 | 16 | Empty editor at 16 |
|---|---:|---:|---:|---:|---:|
| Two events | 990 | 1,397 | 1,677 | 1,711 | 1,417 |
| Longer combined stories | 1,083 | 1,538 | 1,634 | **1,728** | 1,327 |
| Larger symbolic graphs | 1,095 | 1,338 | 1,153 | **1,131** | **1,471** |

Every cell is out of 1,728. Exact binding abstains when no exact program fits, whereas a partially trained cold model still makes predictions. In the symbolic arm the number of fits fell from 22 to 16 as more observations ruled out imperfect histories. This is a real negative transfer result.

At 16 examples on longer stories, a different candidate order also got 1,728. Stripping out the relevant histories, freezing the vocabulary, frequency matching and 192,000 random complete proposals each gave zero. Removing the acquired word mapping from the fitted programs gave zero. Restoring the original axes gave 72, one environment. The trace-guided search made 6,473 calls across the 24 problems and took 4.73 ms. Cold acquisition took 1.77 s. Source revisions took **6.32 s** across those 24 banks before any transfers. These results are compatible with amortization across multiple targets. They are not an end-to-end speed record. [Protocol](REMAP.md) · [binding example](examples/05-remap.json) · [all arms](tables/remap/scores.csv)

### ADAPT • change the algorithm after imperfect alignment

Exact matches are unrealistic when the required computation changes. A second binder scores every target demonstration, expands alternatives from missed comparisons on all errors and keeps up to 32 parents per level under the same call ceiling. Choose by training hits, then smaller code and fewer bindings. Apply up to six unrestricted revisions to its best candidate. This can create new branches inside the bound program. A cold counterpart has the same revision opportunities. The optional selector pays to run both and chooses higher training hits then shorter syntax. These are 24 fresh environments with 24 target demonstrations each.

| Target | Exact binding | Approximate before | After revision | Empty | Choose by fit and size |
|---|---:|---:|---:|---:|---:|
| Long stories | 1,728 | 1,665 | 1,728 | 1,631 | 1,648 |
| Longer passive construction | 0 | 811 | **1,713** | 1,629 | 1,646 |
| Extra rejection at the end | 0 | 807 | **1,728** | 1,628 | 1,648 |
| Larger symbolic | 1,296 | 1,575 | 1,688 | 1,609 | 1,699 |
| Changed internal symbolic step | 0 | 842 | 1,689 | 1,674 | 1,728 |

All denominators are 1,728 intended references. The changed-passive arm required 30 committed edits across 24 environments versus 95 cold, with 1.46 s versus 2.94 s of target acquisition. Relative to cold, history won 13 environments and lost one, with a mean gain of 4.86 points and descriptive interval +1.35 to +8.38. On the changed symbolic rule there were three wins and three losses. The mean difference of +0.87 points has an interval from −4.48 to +6.22. A simple size preference can select the wrong successful fit. It chose history only once on the changed passive surface.

In [the first changed-passive example](examples/06-adapt.json), the selected address lies inside the false child of instruction six, zero-based. Training moved from 11/24 to 24/24 with a single new guard. No location or replacement was supplied. In the new opaque namespace, the affected interval changed as follows.

```text
before    repeat 0 until value(here) = 4073
after     if value(here) = 5164
              then repeat 0 until value(here) = 4073
              else follow 2
```

The full [before](examples/06-start.txt) and [after](examples/06-end.txt) listings retain an unbound test for zero. The held result rose from 34 to 72 of 72. Cold also obtained 72 in that example. Returning to the original convention produced 34. Across all environments, the revised graphs gave just 907/1,728 on the corresponding original stories after the passive change and 857 after the rejection change. These are return tests of a target copy. They show a lack of robust coexistence, even though the archived source graph is untouched. After changing the symbolic rule, the old-rule test fell from 1,505 to 872. The latter test can require different answers to identical inputs. It diagnoses missing context as well as destructive change.

[Protocol](ADAPT.md) · [scores](tables/adapt/scores.csv) · [paired comparisons](tables/adapt/paired.csv)

### FUSE • one executable in a population with no domain labels

The target now interleaves 24 stories with 24 symbolic problems, shuffled into one training set. All have four anonymous, recoded link maps. The editing policy binds the best prior to the mixed population, removes its successes **only from further proposal generation**, and repeats on the residual evidence up to four times. All observations constrain each actual revision. Each import can be used at any eligible interval, then revised internally. The editor starts empty, charges expanded syntax cost and has six passes. There is no explicit route, question-type flag, retrieval or vote at inference. One executable handles both kinds of inputs.

| Learned graph | Stories / 1,728 | Symbolic / 1,728 | Combined / 3,456 | Environments perfect on both |
|---|---:|---:|---:|---:|
| Bank | 1,553 | 1,539 | **3,092** | 7/24 |
| Shuffled word proposals | 1,459 | 1,542 | 3,001 | 6/24 |
| Empty | 768 | 1,215 | 1,983 | 0/24 |

The bank won against empty in all 24 environments. The mean gain was 32.09 points, with descriptive interval +24.71 to +39.46. It fitted 1,092/1,152 training values in 77 edits, compared with 812 in 144 edits from empty. Target fit took 3.93 s versus 4.85 s and the final total expanded sizes were 1,749 versus 949 units. The shuffling control is close, with a difference of +2.63 points and interval −2.83 to +8.10. It disturbs lexical proposals only. It retains useful symbolic structure. The gain cannot be attributed entirely to the lexical tracing algorithm.

**Causal removal.** The first [mixed program](examples/07-fuse.json) tested whether the root carried opaque value 4711. It then used one of two earlier computations. The [first import](examples/07-import-1.txt) alone solved 24/48 training labels and the [second](examples/07-import-2.txt) solved the remaining 24. The table shows the effect of deleting exact imported syntax from the final program and substituting identity.

| First environment | Story references / 72 | Symbolic references / 72 |
|---|---:|---:|
| Intact | 72 | 71 |
| Remove first import | 72 | 0 |
| Remove second import | 0 | 71 |

This striking example is atypical. In a post-hoc check, both source families appeared in the candidate lists for all 24 environments. Both were still removable by exact syntax in only nine. A deletion that reduced correct references in its own family while leaving **every** other-family prediction unchanged occurred for a language import in eight, for a symbolic import in nine, and for both in **only two**. These are existence counts across possible removals. Edited imports can escape this test and chance syntax matches can enter it. No causal conclusion follows from a missing match.

The original terminal boundary was also a shortcut. Appending one unrelated successor to the question root reduced story accuracy to 974/1,728. Adding that same node disconnected changed no prediction. The new edge could affect either the gate or the selected computation. [Protocol](FUSE.md) · [scores](tables/fuse/scores.csv) · [all cuts](tables/fuse/cuts.csv) · [selective effects](analysis/removals.csv)

### STRESS • does training variation remove the shortcut?

Repeat with fresh environments. For varied exposure, six training stories each have zero, one, two or three successors after the question. Keep the same intended answers. Independently damage the equally large control bank by changing every individual column use to a different column before rebinding. All the surface grammar and program sizes remain available. No target location or label about the nuisance is given to the learner. The decision to vary that particular nuisance is supplied.

| Bank arm, 24 environments | Plain | One extra | Seven extra | Root renamed | Seven and renamed | Symbolic |
|---|---:|---:|---:|---:|---:|---:|
| Fixed training | 1,650 | 1,290 | 1,290 | 288 | 72 | 1,422 |
| Varied training | 1,602 | 1,602 | 1,602 | **245** | 245 | 1,412 |

Every denominator is 1,728. With varied training, **all 1,728 predicted addresses**, including mistaken ones, were stable under seven additional nodes. The change in the seven-node penalty was +20.83 points on average, driven by five of 24 environments. The plain score fell by 48. Renaming the root harmed 21 varied environments. The acquisition policy learned to work around one nuisance and retained a different shortcut. Fixed-exposure damaged history scored only 651 story and 1,061 symbolic references, close to 629 and 1,069 starting empty. The utility of intact executable relationships survives a stronger control than lexical shuffling.

[Protocol](STRESS.md) · [scores](tables/stress/scores.csv) · [prediction stability](analysis/stability.csv) · [first environment](examples/08-stress.json)
