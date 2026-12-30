## 2. Discovering where and how to change a computation

### LOCATE-001 and EDIT-001

Starting from an existing tree of partial reads, sequential composition and fallback, I generated 48 branching layouts, five single changes per layout, one double and one unchanged control. Faults included source substitution, reversed dependencies, the wrong combining operation, removal and addition of structure. Training uses 24 graphs with payload collisions. The primary held-out set has 48 larger graphs per task, 35–54 vertices, fewer missing links and unique payloads. The search sees the existing tree and terminal feedback. A separate oracle is given the fault site.

The learner can replace any occurrence by a primitive, a previously present subtree, or a composition or fallback of any two such fragments. To screen a site, propagate the demanded output back through its unchanged surroundings. At a composition, an intermediate must map through the downstream operation to some acceptable endpoint. At an unused branch, an error that cannot be touched rules out a single repair there. This can exclude a site even before choosing its replacement. It cannot establish that an eligible edit actually exists or that only one location is responsible.

| Search on the five single-change families | Exact references / 11,520 | Defined targets / 9,603 |
|---|---:|---:|
| Incumbent | 4,580 | — |
| Random order, 96 checks | 8,043 | 6,495 |
| Existing fragments only | 8,998 | 7,347 |
| Structural cost, 96 | 9,078 | 7,460 |
| Feasibility then cost, 96 | **9,779** | **8,056** |
| Up to two rounds of 96 | 10,145 | 8,408 |
| Exhaustive within grammar | 11,337 | 9,456 |
| Supplied location | 11,379 | 9,477 |

The screened improvement over structural cost was 6.09 percentage points, with 21 layout wins and two losses. The descriptive paired interval was +2.88 to +9.29 points after grouping all five faults per layout. Screening repaired 5,321 held-out errors and damaged 122 previously correct cases. With two simultaneous changes it fell to 1,352/2,304, below cost ordering at 1,393 and above random at 1,083. A screen built on one-fault feasibility can be misleading with two. No clean control was changed.

Of 240 single changes, 23 gave no observed training error. On the other 217, feasibility retained the true location every time and reduced 2,369 positions to 1,301. Full search fitted all 217, recovered the exact target tree 134 times and the true site 177 times. Only 77 had a unique fitting site. There were 523 fitting sites in total. An explanation may yield the right answer by compensating elsewhere. Even exhausting this finite grammar does not identify a unique causal origin.

**An actual repair.** In [row 1](examples/01-locate.json), the old expression was `(((4.2).3).1)`, where a dot means follow the next map. Ten observed answers were wrong. Five of seven locations remained plausible, with two fitting locations in the reference search. The 96-check learner chose occurrence 9, replacing column 2 with 4. It produced `(((4.4).3).1)`. Training errors fell to zero and exact references on larger scenes rose from 6 to 48 of 48. Occurrence numbers are binary paths from root 1. The generator supplies neither 9 nor 4 to the learner as an edit.

**Incremental execution.** On those 217 error-bearing single changes the full arm sampled 3,685 isolated interventions including the chosen changes. All terminal addresses agreed with cold execution and all per-row success flags agreed with the symbolic evaluator. They ran 8,026 computations versus 75,420 cold, taking 65.5 versus 547.8 ms in aggregate. Preparing the candidate graphs in that arm cost another 445.4 ms. The screen itself is not free. Across all 240 single changes it cost 57.6 ms in the screened arm, with 520.4 ms of graph construction and 2.85 ms of candidate scoring. Even 96-check arms prepared 686,550 candidates in aggregate. A gain at fixed scoring budget does not imply faster end-to-end learning.

[Protocol](LOCATE.md) · [scores](tables/locate/scores.csv) · [work](tables/locate/work.csv) · [defined-only audit](analysis/defined.csv) · [paired layouts](analysis/clustered.csv)

### META-001

A successful edit can itself contain references. For example, an acquired pattern that constructs a sequence from the old right child and then the old left child can apply at new sites with different symbols. The learner extracted such substitutions from its own successful source repairs. It counted the patterns by the local operation and parent side. The history includes observationally successful accidents. The capture operation, context features and count estimator are supplied. Crucially, the generator really does condition its hidden edit distribution on those features.

Each of 32 environments supplies 96 repair episodes, then 16 deeper trees with new primitive IDs. Each test tree receives 32 fresh evaluation graphs. At a four-proposal ceiling, the contextual ranking and a direct version issuing relative edits without the complete candidate table both recovered **15,167/16,384** references. Marginal counts recovered 13,608, shuffled associations 13,933, ungated contextual proposals 14,062, fixed structural order and literal prior replay 9,575 each, and random order 9,625. The contextual result included 411/512 complete training fits, 324 true sites and only 231 exact code recoveries. The direct method issued 1,042 total checks. Some trees ended early or had no compatible pattern.

Under the rotated context rule, contextual accuracy fell to 11,200, below the marginal 11,923. Context has predictive force only while its relationship to successful modifications persists. Source learning used 5,254,554 checks. On unrotated targets direct proposal setup through the largest measured budget took about 0.50 s against 5.25 s of broad preparation. These are components of a proposal audit. They do not include identical work or measure the full cost of training.

The evidence supports a learned **ranking of executable relative changes** and transfer across new identifiers and depth. It does not show that the model invented the context language or learned how to search arbitrary new computations. [Protocol](META.md) · [learned captures](examples/02-meta.json) · [scores](tables/meta/scores.csv) · [work](tables/meta/work.csv)
