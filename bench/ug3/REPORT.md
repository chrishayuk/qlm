# Can a graph learn what to change?

**QLM Universal Graph Research · Run 3**  
27 December 2026 · 11:43:30–14:00 UK · Isolated Rust experiments on Knotrail 0.7.7

## Executive summary

**Build a small experimental learner behind QLM's shared graph contracts. Defer large training and production integration.** A bounded editor learned where to change its programs and which computation to write from terminal feedback. It could reuse earlier programs in one graph across mixed symbolic and controlled-language inputs. The researcher still supplied the representation, grammar of edits, search algorithm and learning schedule.

The strongest result concerns **how much new evidence was needed**. With 16 target examples, a learner using prior programs recovered **1,885 of 2,304** intended references. Starting empty with 96 examples recovered **1,360** on the same cases. The advantage held in 15 of 16 environments with one tie. The bank had cost 240 earlier demonstrations per environment. In a separate test, six revision passes with history beat twelve from empty in 23 of 24 environments.

The strongest warning came from a **single changed symbol**. After training on varied story boundaries the mixed graph retained all its predictions under seven extra nodes. Renaming the question mark at the same root dropped correct references from **1,602 to 245 of 1,728**. In another experiment, compactly retaining over 282 billion fitting histories per problem yielded only 12/288 correct references once previously equivalent channels diverged.

The evidence supports transferable program induction and cheaper counterfactual execution within known operations. It does not establish an autonomous general learning algorithm. On ordinary prose, the recursive editor lost to unigram prediction on all three books. The most important next test is whether the learner can retain genuinely different explanations and use later, naturally occurring evidence to revise commitments without losing earlier behavior.

[Inspect three learned programs](examples/graphs.html) · [Reproduce the experiments](README.md)

**Evidence base** · 21 qualification studies, 25 development runs, 67 regenerated tables, 14 Rust tests, 1,521 fit records and 1,521 assessments independently reproduced with a clean executable. Counts describe this prototype. No existing model or production code was changed.

## 1. What changed in this run

The earlier experiments left three loopholes. A researcher could identify the faulty edge. A source history could arrive already labelled as relevant. Two programs could agree on all observed answers and make opposite commitments about the next input. This run removes the first two hints in several settings and measures the consequences of the third.

I used [the previous research and source manifests](prior/history.txt), [selected LARQL records](prior/prior-inputs.txt) and the [pinned architecture](prior/pins.txt) as context. The earlier selected-intervention, shared-history, reopening, field-relocation, TWINS and JOINT results are historical motivation only. They are not included in the counts below. The warning from CRACK-002 informed the use of paired interventions, address scoring and adverse changes of representation. CONVERGE, GRAPH and FORMAT informed the distinction between genuinely executed relationships and a representation that merely describes an answer. No transformer state entered these experiments.

### What the learner sees

Each supervised scene contains a root, occurrences with opaque positive values, and directed relationships. Most experiments expose a small number of anonymous input columns. A column is a partial map from an address to another address. Zero is missing. In the raw-incidence studies only the directed edge list, root and values are observed. In text, the input is an ordered surface stream. A deterministic adapter provides left, right, previous-equal and next-equal occurrence links. They are within the observed context. The start at the final question mark or final observed word is supplied. This makes order, tokenization, exact string equality, record boundaries and an addressable focus available for free. It supplies no parse, named role or target location.

Experience generally includes the **terminal value**, not an address or trace. LOCATE also permits an explicit missing answer. On ordinary text the next actual word supplies the value. A fixture builds a separate intended reference for synthetic evaluation. A learner can observe equal payloads at distinct addresses. Some experiments use unique values, which implicitly reveal the desired endpoint. That is stronger supervision than repeated values. The restricted path experiments use a fixed primitive alphabet across tasks. REMAP and later experiments relax that assumption to an unknown, consistent within-population recoding. Nothing here infers arbitrary changing conventions from no evidence.

### The executable object

Rust serializes a program as operations with ordered operands. Lowering creates a Knotrail dependency graph. Partial maps carry occurrence references. Sequence follows an intermediate reference. A fallback takes the first defined reference. A conditional chooses a branch by existence or payload at a probed address. A bounded loop steps until a test reaches the selected polarity. An absent path or an unresolvable cycle returns missing. The editor operates on the program itself, including occurrences inside both branches. Re-execution reads the resulting graph. Cached vectors, membership masks and search indexes are rebuilt from observations and executable relationships. They are disposable.

| Decision | Realized in the experiments | Remaining researcher choice |
|---|---|---|
| Address | Traverse a selected map, occurrence relation or acquired expression | Root, input adapter and what is observable |
| Extend | Compose an action, insert or replace an interval, create a branch, bind a literal or reuse code | Operator inventory, eligible grammar and budget |
| Select | Test terminal effects through the unchanged continuation, then rank feasible changes | Loss, timing of exposure, ordering and size preference |
| Commit | Save a provisional graph and the witnesses of a selected change | Strict preservation of all observed correct values in the recursive editor |
| Retain | Keep source programs, alternate paths in the exact searches, episode logs and evidence for replay | Which snapshots to offer and when to reopen search |

There is one common reference representation and a shared execution kernel. There are several search algorithms. The tree repairer, sequence joiner, conditional read list and recursive editor use different hypothesis classes. The last editor is unchanged across anonymous graphs, controlled language, mixed inputs and the final ordinary-language test. It receives optional previously fitted programs as extra actions. Several searches use Rust computations on graph effects to avoid compiling every proposal. The scalar binding interpreter is separately checked against deployed graph execution. The host still schedules search and learns empirical edit counts. The graph does not yet implement its own complete acquisition policy.

### Scientific boundary

All experiments are an isolated Rust research spike. See [DESIGN](DESIGN.md) and the [chronological ledger](report/LEDGER.md). QLM provides the architectural constraints. This is direct use of Knotrail, outside the production Address, program executor and weighted selection contracts. The work did not alter QLM, Knotrail, training infrastructure, checkpoints or historical archives. No neural fitting, gradients, pretrained predictions or answer-bearing teacher edits were used. The allowed discrete operations, observed examples, fixture families, episode boundaries and search ceilings are substantial inductive biases.

Each qualification was specified before its fit. Development pilots, including failures, are preserved. A separate process assesses the sealed models and produces held-out records. Later experiments address failure modes with fresh seeds. This is an adaptive sequence of experiments. It is not one preregistered discovery claim. No final answer was used to select an edit, drop an environment, or tune and rescore a model on that population. Deterministic seed-based fixtures and fit and test code coexist in the same binary. The separation is procedural, not cryptographic isolation. No test is proof against all possible syntactic leakage.

**Reading the counts.** A hit measures a correct value. A correct reference requires the particular occurrence, including null only where explicitly allowed. Exact code is equality to the expanded generating expression or word. A perfect episode has every tested case correct. These outcomes differ. Missing or capped solutions remain in primary denominators. The unit for comparisons is the independent environment, with related tasks combined where indicated. Paired intervals use the mean difference plus or minus 1.96 standard errors across environments. They are descriptive, unadjusted for many comparisons and weak with small samples. Adjacent positions in books are correlated. A million tested addresses cannot replace independent fits.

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

## 3. Which distinctions must survive?

### JOINT-002 • credit through a shared continuation

Given a sequence of anonymous maps, a prefix has an address per training world. A suffix has a set of addresses per world from which it would reach the observed answer. Compatibility requires the same suffix to accept the entire prefix vector. The search grows both sides through increasing lengths. There is no known split point or target length. Equal signatures at a given depth share expansion. Every parent and operation remains recorded so different spellings can be reconstructed. The demand is specific to the current observations. New evidence requires rebuilding the equivalence classes.

The general join intersects pages of 64 candidate suffixes. If every accepted set is a singleton, an exact address-vector lookup replaces the page scan. A second optimization rejects prefixes already missing a required defined value and suffixes with an empty inverse image. This is valid for null-preserving sequences. A future operation that could repair a missing reference would invalidate the rule.

* On **204 paired cells**, page and optimized search agreed on layer counts, stopping point, selected computation and extreme witnesses. Small cases also have a flat Rust enumerator. The solver still enumerates two potentially exponential frontiers.
* With six actions, ten labels and length 12, six problems used 671,844 states in total. Both paths gave 288/288 correct test references. Search fell from 1.024 s to 0.278 s, including about 218 ms of expansion and 55 ms of indexing and joining on the faster path. The latter needed 67.2 MB of signature data cumulatively over the six runs. Parents and temporary indexes are additional. Six to the twelfth power is 2,176,782,336 possible words of that length per problem.
* At length 14, none of the six searches finished at a cap of 140,000 states each. At 760,000 each, all six fitted and produced 288/288 references. They accumulated 4,031,075 states in about 2.20 s. A cap is a resource failure, not a proof of absence.
* When six channels reduce to two distinct functions in every training scene, length 24 gives **282,429,536,481** shortest spellings per problem in just **16,382** states. During search, parent counts support ranked reconstruction. Only the two extreme histories are materialized for the comparison. The stored model retains selected witnesses and statistics, not a persisted index for all histories. Once the channels differ, the committed first witnesses achieve **12/288**. This is the strongest counterexample to identifying compact possibility storage with learning which possibility is true.

The lifetime of a distinction matters through the number of reachable address vectors and distinct pending demands. Equal graph effects can last for a long time and then diverge under a new population. These trials bound one source of complexity. They do not establish a universal working-memory law. [Protocol](SCALE.md) · [sizes and times](tables/scale/scores.csv) · [per-depth records](tables/scale/layers.csv)

### BIND-001 • moving fields and equal values

A raw fixture has untyped directed incidences and a query node. Extra two-edge witnesses distinguish some choices from their neighbours. The first adapter supplies both physical ranks and relational paths. After a development failure caused by rotated triangles, I supplied a test for exactly one incoming and one outgoing edge at a middle vertex. This is an important bias. With all 55 structural projections plus 12 rank columns available, the learner chooses its own sequence. All six-step cells below use 24 fits with 16 labels each and 48 held-out graphs per fit. The training generator changes, the policy stays fixed.

| Training layout | Rank reads out of 144 | Reordered / 1,152 | Wider | Cycles | Connector fanout |
|---|---:|---:|---:|---:|---:|
| Fixed | 144 | 13 | 16 | 23 | 18 |
| Ordered or reversed | 90 | 117 | 106 | 90 | 76 |
| Independently shuffled | 0 | 1,141 | 1,134 | 219 | 0 |
| Shuffled, root in interior | 0 | 1,135 | 1,127 | 1,134 | 0 |

Relabelling nodes alone left the fixed model at 1,095/1,152, the same as the sorted layout. It had learned the order of adjacent fields. Introducing some reversals was insufficient. Training away from the boundary removed another shortcut on cycles, while breaking the supplied degree test destroyed performance. This is evidence for a relationship selected under sufficient variation, with no unconditional representation invariance.

With the interior model, changing a relevant edge between equally valued but independently addressed alternatives produced the correct before-and-after references in 1,128/1,152 pairs. The sham changed six predictions. The ungated and position-only controls scored zero on reordered inputs at this depth. If the distinguishing incidences are erased, two identical inputs can demand different addresses. A deterministic learner has the same output on each member of the pair, so it can get at most one right. The tested interior learner returned missing on both. This bound follows from the information supplied, independent of the search algorithm.

[Protocol](BIND.md) · [programs](tables/bind/models.csv) · [interventions](tables/bind/scores.csv)

### WEAVE and REIFY • how much of the adapter can be learned?

WEAVE removes the degree predicate and all insertion ranks. It offers adjacency D, its transpose U, one- and two-step paths, intersections, and presence or absence tests on intermediate vertices. It enumerates 525 formulas in a shared Knotrail graph, then searches for a common sequence of their uniquely defined endpoints. This supplies a powerful relational grammar. The acquired formulas are executable data. In the full arm only two spellings were used across all three depths. One takes a direct neighbour that is also reachable by two forward steps. The other intersects a direct neighbour with two backward steps but disallows an intermediate vertex satisfying the first relationship. The exact [spellings](tables/weave/vocabulary.csv) make this dependence inspectable.

At depth six the full arm achieved **785/800** on ordinary graphs, **785/800** with added incoming and outgoing noise and **779/800** on cycles. The positive-only arm obtained 80/800 on ordinary layouts and the unguarded arm zero. Removing one selected use at a time left 0/4,800 correct. The changed-link test had 782/800 jointly correct pairs. An unrelated exchange moved eight predictions. Adding directed links between the decoys made all 800 wrong. The formulas depend on the particular motifs available.

A more serious failure survives exact training equivalence. Replacing every chosen formula with the last formula from its identical observed-map group kept 785/800 on clean graphs and got **0/800** with both kinds of connector noise. The two programs agreed on all training maps. Choosing the earlier spelling was a consequential bias. The model did not infer which equivalent formula would be stable. At depth six, deriving the maps cost 1.38 s across 20 fits, before 1.54 s of full-arm search.

REIFY asks if successful previous answers can be promoted to intermediate predicates. It starts with 21 base expressions, holds a failed target pending, then tries the existence of one previously fitted result at intermediate positions. The conversion into a predicate and both polarities are supplied. On the hard orientation, history solved 39/48 episodes and 1,560/1,920 references. Reversing the source orientation still solved 36/48, a random predicate 10/48 and the bare grammar none. A simple answer-independent coverage ranking solved **48/48**, with 14,400 trials versus 23,010 for history. This is a negative result for the necessity of experience in this setting. No inference of a new fundamental primitive is warranted.

[WEAVE protocol](WEAVE.md) · [scores](tables/weave/scores.csv) · [REIFY protocol](REIFY.md) · [coverage control](tables/reify/scores.csv)

## 4. When does experience compound?

### GROW-002 • an expanding library

Source tasks use five anonymous maps. Four random length-three programs form the first wave. Later targets combine two distinct previous programs and one primitive in an unknown order. No names, boundaries, generative code or target lengths are passed to the sequence search. The program chosen from 12 examples becomes available as an action, alongside all primitives. Calls expand back into executable code. Each row covers four tasks in each of 24 curricula. Twelve training scenes have 13 nodes and unique values. Each task has 32 fresh larger test scenes, including noninjective maps. The search ceiling is 40 actions, 13,500 states and 18,000 attempts. Equal caps do not imply equal amounts of prior training.

| Primitive length | Exact with history / 96 | Empty / 96 | Relabelled history / 96 | Attempts with history | Empty attempts |
|---|---:|---:|---:|---:|---:|
| 7 | 96 | 96 | 96 | 9,504 | 89,760 |
| 15 | 96 | 0 | 0 | 18,720 | 1,295,904 |
| 31 | 96 | 0 | 0 | 31,008 | 1,295,904 |

At length seven, search took 11.8 ms across the history arm versus 35.8 ms empty. At length 31, 31.3 ms of history search produced 3,072/3,072 correct references. Scratch spent 487.8 ms and hit bounds. Historical exposure costs up to 144 prior examples per curriculum before the final wave. The first three waves in the real retention log used 31,584 attempted expansions across all curricula. Immutable source replay gave 12,288/12,288 references over the four stored waves. Preserving an unchanged prior by construction is a weaker result than avoiding interference after editing shared definitions.

On the last wave with history, 1, 2, 3, 4, 6 and 12 examples gave respectively 0, 1, 33, 85, 96 and 96 exact programs. Randomizing library order or keeping only the most recent wave preserved all 96 at 12 examples. Removing the latest wave left 1/96. Two new external operations were easy, 96/96. One internal mutation gave 13/96. The clearest negative transfer came from unrelated length-eight words. Empty search got **96/96** in 89.5 ms. History got **19/96** in 679.1 ms. A larger unfiltered vocabulary can crowd out the useful search.

[Protocol](GROW.md) · [curves](tables/grow/scores.csv) · [retention](tables/grow/retention.csv)

### SPLICE • opening earlier knowledge

A further search can replace any one interval inside one name in an unknown composition. Empty intervals and identity replacements permit insertion and deletion. The solver uses forward execution and inverse demands to index possible joins. This is an explicit prior of one contiguous change. Training requires invertible actions and unique demands. It is not a general answer to multiple interacting errors.

| Change to a hidden target | Exact expanded code / 64 | Existing names only | Random | Correct parent and literal site |
|---|---:|---:|---:|---:|
| One substitution | 64 | 8 | 1 | 56 |
| Insert | 64 | 24 | 2 | 36 |
| Remove | 64 | 19 | 0 | **0** |
| Three to one | 63 | 2 | 0 | 42 |
| Two separated changes | 6 | 1 | 0 | 0 |
| Unrelated target | 4 | 16 | 0 | 0 |

Each set covers 16 new curricula with four targets per curriculum. A deleted symbol can be explained by a different parent that produces the very same expanded word. Even exact executable code recovery gave no joint parent-and-site recoveries in that cell. In the substitution arm, the sweep accounted for 702,482,724 descriptions in completed sweeps. It did not deploy that many whole programs. Random draws were matched to lookup and insertion counts up to 180,000, not to all represented descriptions. The shifted bank solved zero substitutions. Counts, time and bounds are separate in the [raw table](tables/splice/scores.csv) and [protocol](SPLICE.md).

### TRANSFER-002 • which library applies?

Forty environments each have two eight-action laws. The first eight demonstrations make their channels coincide in pairs. A randomly ordered library contains both alternatives, two near misses and four unrelated acquired programs. Additional observations expose independent channels, with four possible terminal symbols. The two laws use the same inputs, so only differences in the observed terminal evidence can distinguish them. All 520 source fits, including reserves, reproduced the source words. Test graphs grow and use unique values. Both laws count in each environment.

| Additional observations | Right source / 80, direct | Exact direct targets / 3,840 | Right source / 80, flanked | Exact flanked targets / 3,840 |
|---|---:|---:|---:|---:|
| 0 | 21 | 1,102 | 21 | 442 |
| 1 | 48 | 2,355 | 31 | 1,188 |
| 2 | 71 | 3,423 | 52 | 2,402 |
| 4 | 79 | 3,796 | 76 | 3,660 |
| 8 | 80 | 3,840 | 80 | 3,840 |

With no distinguishing observations, supplying the matching bank gave 3,840/3,840 direct answers and supplying its twin gave 124. This measures a researcher-supplied prior. It cannot demonstrate independent selection. On input pairs with different required answers and identical evidence, even a perfect deterministic chooser must miss at least one. With eight distinguishing observations, the empty learner reconstructed 79/80 direct words and got 3,794/3,840 references. Add an unfamiliar primitive to each end and it scored zero under the cap. The mixed learner still achieved 3,840. The corrupted bank failed both full-evidence tasks. The result establishes joint value for discriminating evidence and reusable structure, within a shared alphabet. It makes no claim that target data always identify the applicable history.

[Protocol](TRANSFER.md) · [scores](tables/transfer/scores.csv) · [library switches](tables/transfer/controls.csv)

## 5. From surface words to a recursive graph

The controlled generator interleaves events involving several people and asks for a first or last item. New names and objects, voice, lengths, punctuation, rejected items and time reversal can change separately. Names repeat consistently. The question has fixed wording and always ends the context. The supplied adapter makes lexical matches addressable without specifying which word names a person. No algorithm for possession or grammar is provided. A repeated string can be a different occurrence, and the lexical read is only a cue. These are supervised extraction tasks.

### LANG-002 • conditional reads

COVER starts with a default read. It searches for conditional overrides with positive net gain using observed path masks. This is greedy induction of a decision list. On 16 environments with 96 examples each, the mixed-voice latest-answer learner obtained 1,536/1,536 training hits and held-out references. It also got 1,536 when objects repeated and occurrence identity mattered. Removing equality links left zero. Training with order alone gave 180 and with shuffled labels 58. An expected uniform random position gave about 34. Nearest-example, trigram and exact memorization gave zero with the new object vocabulary. Conventional closed-vocabulary predictors are disadvantaged by that split.

Training in the active voice alone yielded **0/1,536** on passive sentences. Replacing the periods with distinct markers reduced the mixed model to 520. Appending a rejected choice reduced it to zero. Adding first as well as last questions gave 1,297/1,536 training hits and 1,126 held-out references. The learner found useful surface relationships but could exploit punctuation and recency instead of roles. [Language design](LANG.md) · [conditional induction](COVER.md) · [scores](tables/lang/scores.csv)

### HINGE • identify an intermediate by the downstream work it supports

The next study explicitly supplies two conditional reads in sequence. Each can use a path-based existence or equality test with two candidate paths. A first stage produces an address. The second starts there. Neither the intermediate nor its intended meaning is supervised. Candidate pairs are filtered by whether a common downstream computation can explain both branches over all training rows, with minimum support requirements. This is a strong factorization prior.

The same procedure solved new controlled first/last stories and randomly generated symbolic programs built from two conditional traversals. Each family had 24 environments, 96 labels per fit and 96 new cases per test. In **each family**, all 2,304 intended intermediate addresses and all 2,304 held-out final references were correct. The flatter COVER comparison got 1,628 language and 1,109 symbolic references. Its 24 symbolic fits all hit a cap. No shuffled-label HINGE problem fitted. The two-stage generator lies within this grammar by construction. In language, 48 consistent intermediate address signatures across 24 problems and 24 at the best cost illustrate the importance of the simplicity bias.

The assessor replaced each inferred intermediate with the known alternative. Original and redirected answers were jointly correct in all 2,304 cases per family. For symbolic data, 2,252 outputs moved, as distinct branches can have the same endpoint. All language outputs moved. Deleting the intermediate moved every output, while a sham outside the queried entry moved none. These interventions use privileged information only during evaluation. Exact rollback and reference equality were checked. The language model survived punctuation changes but achieved **1,134/2,304** with three events per person and **0/2,304** after a rejection. A fixed move can look precisely like a general earlier-state read when every actor has only two events.

[Protocol](HINGE.md) · [fit ambiguity](tables/hinge/models.csv) · [intervention counts](tables/hinge/scores.csv)

### ITERATE • revising a finite shortcut

Each of 20 new fits first saw 96 two-event stories. Separate lessons added 32 stories with three or four events and 32 with one or two adverbs. At each revision it could edit any interval of six paths in the fitted two-stage program. A supplied bounded repeat-until operation could use a selected step, stop test and polarity. The tests include unseen lengths of five to eight events and gaps of five or seven tokens, together in the same story. The learner never saw those combinations at fit.

The initial graph and finite substitutes each got 383/1,440 combined cases. With the length lesson alone the program got 753 and with the phrase lesson alone 739. Both lessons, either order, or two revisions on their pooled evidence yielded **1,440/1,440**. The intended intermediate was correct in all combined cases. Redirection yielded the right switched answer in every case. Fresh two-event stories still scored 1,440. Changing passive width reduced the result to 687 and changing the verb to 753. Replacing all lexical cues reduced it to zero even though 746 intermediate references were still right.

In the [first logged fit](examples/03-iterate.json), a previous-equal step repeated until no previous equal existed, raising the enlarged training fit from 107 to 128 out of 128. A forward traversal until the observed word *chose* then raised it from 142 to 160 out of 160. The two repeat operators are selected configurations of a supplied abstraction. The learner did not invent iteration. [Protocol](ITERATE.md) · [edits](tables/iterate/edits.csv) · [all regimes](tables/iterate/scores.csv)

### EVOLVE • remove the starting program and the required two-stage shape

Begin with an identity read at the root. At any gap or interval of any current sequence, including inside earlier branches, try composing a path, inserting a bounded loop, or retaining the old code on one side of a new condition. Replacing the containing instruction can discard a predicate or a loop. Their internals are indivisible in this grammar. There is no fault label, target location, branch count or supplied answer procedure.

The editor computes the effects of unchanged suffixes once. Each candidate yields a mask of new successes and a mask of destroyed successes. A guard is useful if it selects some gains and no losses. This credits an intermediate edit by the final result it enables. Require positive gain, maximize it, prefer smaller resulting syntax, then less removal and deterministic scan order. Every accepted edit is deployed through Knotrail and checked against its predicted per-example changes. This is a fixed, greedy, bounded proposal strategy. It protects accidental training hits and cannot cross a loss valley. It may skip a better prefix when two prefixes agree on current data.

The language curriculum is five blocks of 24, moving from active latest to mixed voice, time variation, more events and longer phrases. Symbolic data use exchangeable samples. Six calls have exposure counts 24, 48, 72, 96, 120, 120. The joint arm sees all 120 at every call. Experiments use 20 seeds per domain. Each revision can reach up to 1,200 distinct path signatures per prefix, path depth eight, 256 guard masks, probe depth two, 48 lexical loop cues and 300,000 guard checks. The implementation packs at most 128 simultaneous training rows.

| Policy | Longer combined stories / 1,440 | New symbolic scenes / 1,440 |
|---|---:|---:|
| Ordered | **1,418** | 1,014 |
| All examples immediately | 1,428 | 755 |
| Reversed | 1,433 | 1,095 |
| Shuffled order | 1,340 | 1,082 |
| Conditions without loops | 737 | 1,029 |
| Straight sequences | 0 | 204 |
| Permuted labels | 114 | 19 |

Ordered training ended at 2,395/2,400 language and 1,862/2,400 symbolic hits. All 20 language programs contained both loops and branches. Nineteen were perfect on the combined test. The data do not support a special advantage for the supplied curriculum order. On the unrestricted symbolic trials 23 of 120 ordered scans hit the guard-check ceiling. The width limit skipped many actions in both domains. Ordered language acquisition compared 6,321,312 candidate intervals and actions in aggregate. Preparation took 4.10 s, search 6.42 s, full revisions 10.79 s. The 1,440 combined deployments took 107 ms in batches and used 1,017 graph nodes summed across the 20 batch plans. The symbolic arm compared 2,580,740 candidates and used 4.67 s in revisions.

New people, seven people, time reversal and answer-payload changes all gave 1,440/1,440 in the ordered arm. Unique punctuation gave 693, changed passive width 709, rejection 710, long unfamiliar verbs 744, and fully replaced word names zero. The ability to discover conditions and repetition did not imply lexical or structural invariance.

#### Inspect an actual program

The [first ordered trajectory](examples/04-evolve.json) fits 0→24, 38→48, 61→70, 79→93, 108→117 and 117→120 answers on the successive exposures. Its first change writes `0 0 0 2 1 1`. The final [machine listing](examples/04-evolve.txt) is shown below with symbolic column names. L and R are adjacent steps, P is previous equal. Tests are relative to the address at that point. The repeated test in the last branch is present in the actual model.

```text
L L L
if value(R R) = 'last' then stay else P
if value(L) = 'did' then P else repeat P until P is absent
R
if value(here) = '.' then stay else repeat R until value(here) = 'chose'
if value(here) = 'chose'
    then [if value(here) = 'chose' then stay else P] R
    else L L L L L
```

For the first fresh example the query is *what did peter choose first ?* Earlier in the mixed stream appear *mask was chosen by peter* and *peter chose letter*. The recorded target and output are both occurrence 27, *mask*. When the separators change, this same program returns occurrence 35 in the paired test. It can learn to find a previous mention and still rely on a fixed offset and a specific period.

[Protocol](EVOLVE.md) · [programs](tables/evolve/programs.csv) · [work](tables/evolve/models.csv) · [scores](tables/evolve/scores.csv)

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

## 7. Is earlier experience buying more than extra compute?

These two additional qualifications used the unchanged executable from STRESS with new inputs and independent seed ranges. The questions, budgets and scoring rules were recorded before scoring their populations. No new operation was fitted to any preceding evaluation.

### BUDGET • challenge the comparison with longer searches

The same source programs and 48 mixed demonstrations per environment were used in each comparison. Before scoring the held tests, vary the revision allowance and maximum number of residual proposals. A maximum of four does not require all four to be proposed or used. Each of 24 environments has 72 new cases per family. Target time is measured for the entire arm, including binding if used, across the 24 environments. It excludes the cost of creating the source histories.

| Passes | Imports allowed | Train / 1,152 | Stories / 1,728 | Symbolic / 1,728 | Both / 3,456 | Target time |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 320 | 151 | 463 | 614 | 1.03 s |
| 2 | 4 | 807 | 1,070 | 1,155 | 2,225 | 1.90 s |
| 6 | 0 | 777 | 959 | 851 | 1,810 | 4.32 s |
| 6 | 4 | 1,049 | 1,465 | 1,364 | **2,829** | 5.03 s |
| 12 | 0 | 953 | 984 | 898 | 1,882 | 9.92 s |
| 12 | 1 | 1,058 | 1,092 | 1,316 | 2,408 | 9.75 s |
| 12 | 2 | 1,114 | 1,434 | 1,378 | 2,812 | 7.88 s |
| 12 | 4 | 1,115 | 1,464 | 1,360 | 2,824 | 8.07 s |

History at six passes beat empty at twelve in **23 of 24** environments. The mean gain was 27.40 points, with descriptive interval +18.98 to +35.85. The two treatments examined 8.79 million versus 19.46 million candidate replacements and 1.48 million versus 10.57 million guard checks. The source bank added 6.11 s of revision work to the six-pass arm. Charging these times once gives 11.15 s before assessment, above 9.92 s. At equal six-pass limits history took longer on this population. A speed advantage depends on reuse and on the competing search policy.

The extra passes with history increased training hits from 1,049 to 1,115 and reduced held references from 2,829 to 2,824. There is little evidence for four imports over two in this setup. At twelve passes with one import, five scans hit the check cap. The number of imported programs and the opportunity to reuse them matter separately from how long search continues. [Protocol](BUDGET.md) · [cost and accuracy](tables/budget/scores.csv) · [all seeds](tables/budget/seeds.csv)

### DOSE • compare different target sample counts on the same cases

For 16 new environments, take nested training prefixes of two fixed 120-scene streams and shuffle the pooled observations. There are six revision passes. At every prefix score only the same final 72 scenes per family. The saved evaluation files include all observations after the prefix. The aggregation verifies the Rust totals and then counts correct references on this fixed tail. Substantial variation in the bank result across replications, even at the same exposure, makes same-seed contrasts important.

| Labels per family | Bank / 2,304 | Empty / 2,304 | Bank on boundary probe / 1,152 | Fits all training labels, bank / 16 |
|---:|---:|---:|---:|---:|
| 2 | 897 | 174 | 295 | 16 |
| 4 | 1,701 | 266 | 714 | 15 |
| 8 | **1,885** | 1,038 | 803 | 14 |
| 16 | 2,012 | 1,199 | 819 | 13 |
| 24 | 2,028 | 1,331 | 586 | 13 |
| 48 | 2,007 | **1,360** | 429 | 11 |

At eight labels per family with history, accuracy was **81.8%**, versus **59.0%** starting empty with 48 per family. Fifteen environments improved and one tied. The paired gain of 22.79 points has a descriptive interval of +15.04 to +30.53. The bank used 16 target demonstrations against 96, but had already consumed 240 source demonstrations per environment. Counting them once yields 256 versus 96 examples. This is sample efficiency in the new situation. It does not show better lifetime data efficiency.

Two observations per family gave perfect training fits with history but only **38.9%** on the common tail. More examples did not reliably improve the boundary probe. The probe fell from 819 correct at 16 examples per family to 429 at 48. More same-convention data can select a brittle rule with high support. There is no evidence here that simply extending training will eliminate incidental cues. [Protocol](DOSE.md) · [curves](tables/dose/scores.csv) · [paired outcomes](tables/dose/paired.csv)

## 8. What survived ordinary English?

Two experiments used unfiltered next words from the supplied local Gutenberg editions, one with lexical outputs and one with the recursive editor. Tokens are lowercase alphabetic runs without the Gutenberg wrappers. A window contains the preceding 24 tokens, including already observed words at preceding evaluation positions. No future token or prediction from another system is an input. A repeated surface occurrence is available only through the fixed stream adapter. Earlier researchers used these books. Training spans can overlap older training data. Evaluation uses other documented offsets. These are contiguous text samples from three books, not a general language benchmark.

### PROSE • conditional read lists with learned vocabulary outputs

Train on 32,768 consecutive Austen targets beginning at offset 2,400. Permit 24 clauses and 48 frequent training labels as candidate constants. The fitted list got 2,541 training hits. Only one output clause read a local position, using previous equal followed by right. Conditions can themselves use the occurrence graph. Other clauses could emit learned word constants. The table records correct next words on every target.

| Text and offset | Model | Erase equal links | Unigram | Backed-off trigram | Local emissions correct / made |
|---|---:|---:|---:|---:|---:|
| Austen 80,000 · 4,096 words | 307 | 297 | 196 | **445** | 25 / 499 |
| Melville 206,000 · 8,192 | **641** | 610 | 595 | 529 | 83 / 1,238 |
| Shelley 72,600 · 2,048 | **150** | 150 | 87 | 144 | 10 / 224 |

Austen fell well short of the trigram. On that same section, removing equality from training gave 303, restricting outputs to references gave 97 and shuffling training labels gave 186. In Melville the smallest 8,192-position fit actually got 667, more than the larger fit. Removing equal edges changed 1,197 Melville predictions but only 31 net hits. A net improvement on a book can come largely from frequent words. It does not demonstrate role induction or consistent scaling. [Protocol](PROSE.md) · [clauses](tables/prose/clauses.csv) · [scores](tables/prose/scores.csv)

### READ • the same recursive editor with no lexical output

This is the stricter cross-domain test. Fit on each of four Austen stretches, 16 packets of 120 consecutive positions each. Up to six revisions per packet use exactly the mixed study's engine. A model may reuse programs acquired on earlier packets. A separate 512-word development section chooses one graph for deployment. Shuffled training targets also get that legitimate selection signal. No n-gram or other conventional fallback participates in generation. The following are **mean correct counts** across the four fits against the same held positions. Fractional counts reflect this averaging.

| Held words and offset | Empty | Earlier programs | Shuffled | Local mode | Unigram | Trigram | Reachable |
|---|---:|---:|---:|---:|---:|---:|---:|
| Austen 67,900 · 2,944 | 69.5 | 75.75 | 59.25 | 73.5 | 108.5 | 181.75 | 590 |
| Melville 111,200 · 4,096 | 176.5 | 175.25 | 150.75 | 242.75 | 290 | 277.75 | 818 |
| Shelley 18,800 · 4,096 | 121.25 | 126.75 | 106.5 | 162 | 205.75 | 255.75 | 859 |

The best possible pure address read here is limited to roughly 20% of targets. Even within that ceiling the recursive editor captures only a small fraction. On Melville, the history model averaged 14 hits on the 77 reachable targets unseen during training and validation. Erasing equality links reduced all-word hits from 175.25 to 91.5. It really uses occurrence structure and is still behind unigram on all three texts. Gains from earlier programs over independent fits are small and inconsistent. The supplied repeated-word relation is doing substantial work. This is negative evidence for the present learner as a general mechanism for ordinary word prediction.

[Protocol](READ.md) · [per-block results](tables/read/blocks.csv) · [reference outcomes](tables/read/scores.csv) · [baselines](tables/read/base.csv)

## 9. Cost, scaling and independent verification

### What was measured

The host was Apple silicon running Darwin 27.0.0, Rust 1.98.0 and Python 3.12.2. Each fit and assessment is a bounded, single-process Rust invocation. Some independent processes overlapped on a shared machine. The following numbers are measured process wall time, not a promise of throughput. Fit includes all baselines, interventions and acquisition controls in that study. Assessment includes constructing test graphs and any assessment-only controls. MiB is the greater peak resident set of the first two processes, measured with Darwin wait4. Fit files are JSON experiment records, including statistics, training trajectories, multiple arms and evidence. These file sizes are **not** compressed model sizes. The program-size and graph-node columns in the linked tables are more informative about the executable.

Across the first fit and assessment of all qualifications, the 21 jobs in each stage used 702.16 and 147.86 summed wall seconds respectively, 552.70 and 117.28 user CPU seconds, and wrote 45,448,719 and 38,988,969 bytes. Peak first-fit memory was 407.3 MiB in JOINT-002. Replaying the sealed models and repeating their original fits took another 155.03 and 640.38 summed wall seconds. Repeated study arms and source reacquisitions count in these totals. They exclude compilation, development, reporting and the additional clean rebuild. Job overlap means the sum is not elapsed research time.

| Study and protocol | Input rows | Fit s | Test s | Peak MiB | Fit KiB |
|---|---:|---:|---:|---:|---:|
| [LOCATE + EDIT](LOCATE.md) | [336](runs/locate/repairs.spec) | 6.72 | 0.96 | 11.8 | 1,227 |
| [META](META.md) | [32](runs/meta/patterns.spec) | 61.29 | 3.48 | 246.5 | 11,726 |
| [JOINT-002](SCALE.md) | [414](runs/scale/joint.spec) | 6.79 | 1.07 | 407.3 | 797 |
| [BIND](BIND.md) | [72](runs/bind/incidence.spec) | 5.42 | 11.87 | 34.1 | 1,374 |
| [WEAVE](WEAVE.md) | [60](runs/weave/unlabelled.spec) | 8.91 | 9.56 | 134.6 | 654 |
| [REIFY](REIFY.md) | [48](runs/reify/return.spec) | 5.94 | 1.79 | 29.7 | 2,059 |
| [GROW-002](GROW.md) | [24](runs/grow/academy.spec) | 13.22 | 5.04 | 30.2 | 9,924 |
| [SPLICE](SPLICE.md) | [16](runs/splice/interval.spec) | 124.62 | 0.94 | 25.9 | 1,011 |
| [TRANSFER-002](TRANSFER.md) | [40](runs/transfer/twins.spec) | 22.85 | 6.20 | 17.4 | 5,371 |
| [LANG-002](LANG.md) | [48](runs/lang/stories.spec) | 0.91 | 6.33 | 17.3 | 201 |
| [HINGE](HINGE.md) | [48](runs/hinge/wires.spec) | 60.70 | 2.36 | 83.6 | 97 |
| [ITERATE](ITERATE.md) | [20](runs/iterate/length.spec) | 8.78 | 5.03 | 209.0 | 104 |
| [EVOLVE](EVOLVE.md) | [40](runs/evolve/tape.spec) | 93.69 | 25.23 | 162.9 | 833 |
| [REMAP](REMAP.md) | [24](runs/remap/recode.spec) | 11.01 | 4.85 | 157.4 | 580 |
| [ADAPT](ADAPT.md) | [24](runs/adapt/adapt.spec) | 25.67 | 2.35 | 145.5 | 633 |
| [FUSE](FUSE.md) | [24](runs/fuse/fuse.spec) | 21.56 | 4.83 | 139.3 | 492 |
| [STRESS](STRESS.md) | [24](runs/stress/challenge.spec) | 33.00 | 2.44 | 142.1 | 808 |
| [BUDGET](BUDGET.md) | [120](runs/budget/allowance.spec) | 78.96 | 9.61 | 157.6 | 1,812 |
| [DOSE](DOSE.md) | [96](runs/dose/labels.spec) | 81.45 | 28.75 | 348.1 | 1,371 |
| [PROSE](PROSE.md) | [7](runs/prose/words.spec) | 5.58 | 4.07 | 139.2 | 2,647 |
| [READ](READ.md) | [4](runs/read/read.spec) | 25.08 | 11.08 | 44.8 | 663 |

The dominant bottleneck changes with the task. With many programs sharing exactly the same effect, distinguishing later histories costs more than storing a compressed frontier. With many distinct effects, enumerating the frontier dominates. With a nested editor, each candidate prefix, interval, guard and possible continuation multiplies the work. The recursive experiments are limited to 128 simultaneous rows and the incidence join to bounded address masks. Repeating 120-word packets does not demonstrate a scalable optimizer over an entire corpus. The measurements are strongest for locating wasted work. They cannot predict costs at foundation-model scale.

### Verification trail

1. Each snapshot contains its own Rust sources, configuration, archived executable, plan, protocol and SHA-256 digests. Every qualification has separate original fit, held assessment, replay and retraining receipts. No held response is used in the fit invocation. The fixtures and held outcomes are reproducible from the published seeds.
2. The [cold build](receipts/cold-build.log) used a fresh extraction of a compressed source snapshot with a new Cargo home and target directory, offline vendored dependencies, formatting, lint with warnings as errors and 14 tests. It includes property checks against flat enumeration, failure domains, loop termination, aliasing, control-flow replay and exact small-dictionary binding.
3. All 40 active source files, 389 Knotrail files and 1,136 dependency files matched the first extracted snapshot. All 1,845 files in its 42 run directories also matched. The two later budget and sample controls and their development runs reused that frozen executable source. Each has its own input and execution record. [Identity check](receipts/snapshot-identity.txt) · [source pins](prior/pins.txt)
4. The newly built executable refitted and reassessed all **1,521 configuration rows**, including repeated configurations and baselines. Both normalized records matched in every case. Only fields named `us` or ending in `_us` are excluded. The clean repeat took 550.406 summed process seconds. The original 19 studies ran from the extracted snapshot. The two supplements ran against the sealed additional input files with the same clean executable. This is independent rebuilding and rerunning on the same machine, not an independent implementation of the learner. [Receipt](receipts/confirmation.txt) · [original set](receipts/refit.jsonl) · [budget](receipts/refit-extra.jsonl) · [sample sizes](receipts/refit-dose.jsonl)
5. All 46 configuration planners regenerated the sealed inputs, and all 67 qualification CSV files were regenerated byte-for-byte. The extra analyses in `analysis/` are post-hoc descriptive checks. The final bundle includes its own manifest. [Plans](receipts/plans.txt) · [tables](receipts/tables.txt) · [process costs](receipts/costs.csv)

### Reproduction

Extract the archive, enter its root and use Python 3.12 with modern Rust and Cargo. Full details and one-row alternatives are in the [offline runbook](README.md). The following runs are local. No model registry, network or production checkout is required.

```sh
python3 verify_bundle.py
python3 check_plans.py
python3 check_tables.py
python3 check_refits.py
build_log=$(mktemp)
sh cold_build.sh > "$build_log"
exe=$(tail -1 "$build_log")
python3 reproduce.py --exe "$exe" locate/repairs:1 evolve/tape:1 fuse/fuse:1
proof=$(mktemp)
python3 confirm_all.py --exe "$exe" > "$proof"
python3 check_refits.py "$proof"
```

The report's hyperlinks resolve relative to the extracted root. The HTML includes the analysis, tables and visual summaries directly and works without an internet connection. The machine-readable evidence is alongside it. Browser scripts and a web server are unnecessary.

## 10. Decisions for QLM and Knotrail

### Thirteen questions answered

| Question | Assessment from this run |
|---|---|
| 1. Can it locate the problem? | **Sometimes.** Feasibility improves ranking and preserves all 217 observable single sites. Only 77 were unique. Multiple faults can defeat the screen. |
| 2. Can it discover how to edit? | **Within a supplied grammar.** It can independently replace a source, branch, compose a path or install an iteration. No evidence of inventing the grammar. |
| 3. Can it ignore physical representation? | **Conditionally.** Reordering, relocation and global recoding are tractable with variation and invariant structure. Erased cues, triangles and new lexical markers defeat it. |
| 4. Can it select relevant prior experience? | **Yes when distinguishable.** Unknown source and alignment can be recovered. Identical evidence limits identification. A poor bank can cause abstention or wrong commitments. |
| 5. Can it create reusable operations? | **Yes as executable compositions.** Earlier learned graphs become actions or predicates. Conversion to an action or predicate is supplied. There is no expansion of the underlying computable operation set. |
| 6. Does knowledge accelerate learning? | **On related problems.** It reduced target observations and work in some regimes and hurt unrelated search. Prior acquisition and lookups cost real time. |
| 7. Can it learn an editing strategy? | **Narrowly.** It acquired contextual frequencies over captured substitutions, generalizing to deeper trees. The estimator and context coordinates are fixed. Rotation reversed the advantage. |
| 8. Can one mechanism span domains? | **Yes within this substrate.** One editor handles anonymous graphs and surface tokens. One learned graph handled a mixed stream, with frequent dependence on incidental cues. Arithmetic was not independently qualified. |
| 9. Does it learn from language? | **Controlled extraction, yes.** Ordinary text supplied some usable reference evidence. The recursive method lost to unigram on each book. No competitive language result. |
| 10. What remains supplied? | The observation adapter, primitive maps, equality, root, episode boundaries, responses, grammar, conditional and loop machinery, exposure schedule, costs, caps, branch search, replay rule and the assumption of stable populations. |
| 11. What dominates? | Discovering and checking alternatives. Frontiers grow combinatorially. Materializing candidate maps and revisiting all interval contexts can cost more than scoring or deploying the winner. |
| 12. Smallest credible architecture? | An occurrence graph, executable partial reference operations, conditional composition and bounded traversal, a revision record with replayable witnesses, and an independent policy for proposing and retaining alternatives. This is a supported design hypothesis, without a minimality proof. |
| 13. Implement and train? | **Proceed with an isolated shared-contract prototype and small diagnostic runs. Defer production integration and large training.** No checkpoint, release or promotion is proposed. |

### Engineering recommendations

**QLM should own learning.** Use one immutable, addressable expression graph for learned operations, with per-use occurrence IDs, separate revisions of working state and reproducible provenance. Begin with reference composition, definedness, comparison, selection and a bounded traversal with unresolved results. Reuse the existing common Address, program execution and selection contracts. Preserve dependencies of actual and alternative reads. Store edits as references to the prior expression, operand captures, new expression, witness set and rollback target. Retain evidence separately for value correctness and identity correctness. Never turn an exact training tie into permanent referential equivalence.

The initial prototype should run the archived examples through QLM's shared executor and reproduce outputs, pending results, branch isolation and counterfactual effects. Require deterministic replay and lossless rollback before accepting any performance optimization. Carry the usual architecture, information loss, causal, hidden dependency and resource reviews through integration. Retire the experimental lowering and scalar proposal interpreter once shared execution and traced interventions achieve parity. This research adds no alternate production path. A fitted program library should be a bounded part of model data with provenance and version references. Begin by measuring the cost of an import before expanding every historical program at every site.

**Knotrail should remain domain neutral.** Existing ordered graphs, compute sessions and interventions were sufficient for the trials. No production defect or urgent missing primitive was established. First map the following demands to existing APIs. Where gaps are demonstrated, prioritize batched, occurrence-scoped speculative edits with exact restoration of values and dependency provenance, reusable demand and inverse-image indexes invalidated by revision, and a way to retain distinct witnesses while sharing equivalent execution results. Include unresolved loop exits, cancellation and counters for invalidation, live bytes and nodes rerun. The evidence supports incremental interventions. It does not justify moving search policy or semantic templates into Knotrail.

**LARQL remains an independent comparator.** Share paired tasks and protocols for outcome-preserving implementation changes, intervening on the weakest cue and selective subgraph removals. Keep all extracted neural features and target distributions outside QLM training. The graph research can borrow the falsification method without importing the answer.

### Next research programme, in order

1. **Learn which distinctions to reopen.** Keep several equally fitting programs whose predictions diverge under candidate continuations. Compare delayed commitment to the first minimum and to random retention under identical peak bytes. Feed ordinary subsequent observations without requesting teacher answers. Require both changed and original stories in random alternation, including cases where the old and new conventions are distinguishable and identical-input contradictions where they are not. Measure time to recover and regressions on all prior regimes.
2. **Learn where to spend search.** Learn a conditional ranking from error traces, surviving demands and past repairs, deliberately withholding the true context coordinates. Test novel grammars and multiple simultaneous faults. Compare at matched wall time and peak memory with direct cost search, feasibility alone, marginal counts and a same-size irrelevant library. The goal is to reduce full-table construction as well as candidate checks.
3. **Make sharing reversible.** Test equivalences that remain valid for different delays before a distinguishing read. Charge the complete witness index, including parent edges, and measure the cost to split after delayed evidence. Require exact replay against unshared evaluation. Compare the cost of demand repair with reconstruction from scratch.
4. **Attack the routing shortcut.** Train without perfectly aligned lexical marks or graph boundaries. Hold out joint shifts in vocabulary, width, topology and source conventions. Require both domains to retain useful accuracy when any one cheap cue is removed. Score selectivity of edited descendants with provenance, including cases where exact syntax no longer survives. This addresses the gap between 24 source proposals and two clean double removals.
5. **Join structural and lexical learning on ordinary text.** Give one graph the same opportunity to address a local occurrence or a vocabulary reference. Learn their selection under common scoring and measure held-out probability, calibration, exact identity where knowable, rare words, nonrepeating targets and causal dependence on links. Use new books, a genuine held-out corpus, a competitive smoothed n-gram comparator and a frozen cost budget. Reject a language claim based solely on synthetic QA or a small difference on one book.

### Decision

The measurements support a useful optimization, a bounded acquisition method and reusable executable compositions. They also disprove the stronger claim that exact fit, efficient sharing or repeated success is enough to select a stable explanation. The closest result to the requested full cycle is FUSE together with BUDGET and DOSE. A previously empty graph learned programs, used their effects to propose new branches on mixed data, revised a single executable and often needed fewer target demonstrations. The policy that organized this process was still supplied. Autonomous discovery of a general learning mechanism, stable open-ended self-modification and production language readiness remain unproved.
