# Declared features, scorers and gates

Status: a design reviewed by the engine owner and Guardian, with a first step implemented
([what is implemented](#what-is-implemented)). The rest is still a proposal. It covers "model-defined graph
paths, scoring features and gates" and "observations available without a gate", two items of a priority list the
owner gave the engine sessions on 26 December 2026 (relayed between sessions, not posted on GitHub). It states what
learned write proposals, programs over typed references and a generic checkpoint section need from it. It adds no
register: the debts it answers are DB-81 to DB-90 and the rows named below. Revised after Guardian's design review and the
engine owner's review of the mapping.

## The problem

What a read may look at is a closed list in Rust, one list per read. Adding an input means editing the engine.

| Read | Closed list | Where |
|---|---|---|
| Reuse | 20 path types (`Path`) and 7 gate inputs (`Input`) | `occurrence/reuse.rs`, `occurrence/gate.rs` |
| Numeric | 6 address families (`ADDRESS_FAMILIES`), 15 flags (`Flag`) | `compose/numeric_step/address.rs`, `quantity/scorer/templates.rs` |
| Copy | 4 fixed gate features | `copy_read/params.rs` |
| Slots | Scoring formula and floor in code; writes follow fixed rules | `slots/read.rs`, `compose/rules.rs` |

Several variants also encode language: "the sentence before the last", "the last two words", "three to four sentences
back". "Where code goes" puts such knowledge in model data.

## What already exists

- **A path whose relations are data.** `qlm_block::reads::path::WeightedPath` follows named relations in order, multiplies
  edge weights, and returns its support (`PathTrace`).
- **Addressing with declared operands.** `qlm_block::reads::walk` scores candidates from a `Query`, `Keys`,
  `Candidates` and a `Kernel`.
- **One selection.** `cycle::selection` applies a gated proposal with a declared `Reduction`.
- **A counted gate.** `CountedGate` maps a key of binned values to a weight with back-off.
- **Seven policy groups in format 3**, all required and all null today. The engine refuses any non-null group as
  unread (`del4-native-format.md`).
- **Declared wiring of programs.** `graph_calls` names, per use, a program, ordered sources and a view.

## Proposal

### 1. A feature is a declaration

A feature is model data. The engine has one evaluator for all of them, and no branch in it serves one feature.

| Part | Meaning | Values |
|---|---|---|
| `anchor` | Where the walk starts | the pending position, a candidate, operand *i* of a derivation, a candidate triple |
| `path` | Relations to follow, in order | relation names, as `WeightedPath` takes them |
| `where` | Which reached nodes count | node kind, origin modes, a relation's name |
| `reduce` | How reached nodes become one result | `exists`, `count`, `sum`, `max`, `nearest` |
| `shape` | A supplied transform of a number | identity, `ln(x)`, `ln(1 + x)`, signed square, bin edges with an explicit absent bin |

Rules for the closed sets:

- **No member names a linguistic unit or a task.** `nearest` measures distance along a relation named in the
  declaration (an order relation, a membership relation). "In sentences" and "in tokens" are not engine options.
- **`max` and `nearest` return a reference as well as a number.** The chosen node is part of the result, so a later
  step can consume it (rule 2). The tie rule is declared; reuse today breaks a tie to the later occurrence.
- **Two anchors.** A feature may compare what two anchors reach: `same` (the two walks reach one node) is the only
  comparison. "This candidate's latest use is the Token just before the gap" is the candidate's walk to its latest
  use and the pending position's walk one step back reaching the same Token. The comparison is between occurrences,
  not forms: equal words can be different referents.
- **Products.** A product is declared as a pair of named features. There is no expression language.
- **No stacking.** A feature may not read a scorer's or a gate's output, except through a graph write that has been
  committed. Without this rule, gates feeding scorers feeding gates would be a learned affine and activation stack,
  which the architectural principles exclude.

**Engine inputs are separate.** An engine input is a lookup of a model array or of the base distribution, keyed by
one node, with no computation over the graph (a word's rarity, the base log-probability, the base's odds). It is a
statistic, not a relation. It is declared with a type, a name and provenance, and its witness is the row. Anything
that computes over the graph fails this test and must be a written relation; match runs are one (section 5).

### 2. Four outcomes

A feature evaluates to one of four outcomes:

| Outcome | When |
|---|---|
| value | the walk reached at least one counted node |
| absent | every relation is declared, the walk completed, and nothing counted was reached |
| waiting | the walk crossed something unresolved, such as a Token whose word is not yet known (rule 5) |
| refused | the allowance was spent, or the walk met a malformed row |

A consumer may assign a meaning only to absent (an explicit bin, or a declared default). On waiting or refused it
may wait, refuse or visibly abstain; it may not substitute a number. Reuse today treats a Token whose word is not
known as matching nothing. Under this contract that is waiting, not absent, so the reuse test must either show the
two agree on its populations or report the difference.

A relation name the graph's schema does not declare is refused **when the model loads**. A misspelt name in model
data must never read as absent.

### 3. Scorers and gates name features

- A **scorer** is a list of (feature, scale, weight). It gives a log score to each candidate and enters selection as a
  `Reduction::LogScore` proposal.
- A **gate** is a list of features and one of two fitted forms: logistic (bias and weights) or counted (bin key into a
  `CountedGate`). It decides whether and how strongly a proposal opens.

Two reads that name the same feature share one evaluation at a position (rule 4). Sharing must not change
accounting or results: every reader is charged the full walk, as if it had evaluated the feature alone, and the
value, support and outcome are the same whichever read ran first. Sharing saves time, not allowance. So adding or
removing an unrelated read cannot move another read across its refusal boundary, and the exact and one-short limit
tests hold per read.

### 4. Evaluation contract

- **Charged.** Every edge inspected debits the step allowance, with exact and one-short limits.
- **Deterministic.** Candidates and reached nodes are visited in graph order; sums use the pairwise reduction.
- **Witnessed, including what was not found.** A result records the relations it walked and from which nodes, not
  only the edges it took. A write to any relation a feature names, at a node its walk visited, invalidates the
  result. That covers a new edge the walk would now reach, which matters for absent, `count` and `max`.
- **Causal as of a revision.** A feature reaches only observations that precede its anchor in document order, as of
  the revision it is evaluated at. An edit to an earlier Token is a new revision: it invalidates, and the feature is
  evaluated again. It is never read as "later".
- **Identity.** A declaration has a content id. A step's identity includes the ids of the features and inputs it
  reads.

### 5. What ingestion must provide

A feature can only walk relations that are on the graph. Much of what is needed is already written for every Token:
order (`sequence::PRECEDES`, with position attributes), membership of exactly one Sentence node, and origin. Two
things are not: numeric mentions are written only when a gate opens, and the numeric scorer recomputes sentence
membership from tokens and ignores the Sentence nodes (LI-3), which is a reader's fault, not a missing write.

- Ingestion keeps writing order, Sentence membership and origin for every observed token, regardless of any gate.
  Every reader uses them; none recomputes them.
- **Forms stay plural, later.** Ingestion should link a Token to each form it could be, as weighted alternatives,
  and leave commitment to a separate decision (rule 3). Today `token_form` refuses more than one form edge. This
  change comes after the reuse test, so that the comparison stays readable.
- Ingestion does not interpret: no "question", "unit" or "subject". Those are relations for a learned write
  proposal to add.
- **Match spans are already a relation.** `Graph::prepare_runs(relation, Demand)` writes `occurrence.match`, taking
  the form relation's name as an argument; reading it unprepared is refused (`OccurrenceNotPrepared`). Copy and reuse
  both use it. What is missing is a declaration in the model of who demands it and to what depth: today the operator
  supplies the `Demand`. Its limit: it holds spans from the pending gap to each earlier Token, for the current
  prefix. It is not a relation between any two occurrences, and no feature may be specified as if it were.

### 6. What the later steps need from this

- **Write proposals.** A proposal scores candidate triples (holder, relation, value) with a scorer and opens them
  with a gate. That is why an anchor may be a candidate triple and `where` may test a relation's name. The result is
  a `GraphWrite`, settled by the existing write list.
- **Programs over typed references.** A program's operands are chosen by the same vocabulary: an anchor and a path
  yield ordered node references. The `views` of `graph_calls` (index, link, payload, value) become paths, and a
  program's outputs become proposed triples.
- **A generic section.** One section, admitted by format 3, holds features, inputs, scorers, gates, and what each
  feeds. The existing null policy groups are where a read's use of search, versions, identity, commit, wake and
  retention is declared. A read is admitted when the engine reads every group it uses.

## What is implemented

The first step is `crates/qlm-block/src/declared`: the declaration types, their load-time check, and one evaluator
(`Frame`). The reuse read is its first user.

| | State |
|---|---|
| Declaration types (`Feature`: quantity, reach, pick, measure, shape; engine inputs; products of two) | implemented, serialised with one spelling, checked when the model loads |
| One evaluator with no branch for a read or a named feature | implemented (`Frame::read`, `Frame::value`) |
| Reuse's 18 path types and 7 gate inputs as declarations | implemented: each name is a supplied declaration (`Path::declaration`, `Input::declaration`), and the old per-name arithmetic is deleted. Values are bit-identical on 400 generated documents against a reference kept in the tests |
| Declarations that travel in the checkpoint | implemented for additions: a policy may carry `declared` features for its gate and its candidates (version 5; version 4 is the program form's, and a section's version chooses the form that reads it). A policy without them is spelled and hashed as before (version 3), so every existing checkpoint loads with its id unchanged |
| A feature added by data alone | implemented and tested: a count over a relation the engine has no name for, with a relationship-only intervention and an unrelated-edge control. The declaration and its weight are supplied in the test; nothing is fitted or acquired there |
| Fitting weights of declared features | implemented in the reuse fit (a request may supply declarations; each gets a weight). Not yet exercised on a corpus |
| A path whose relations and their order are data | implemented: `Reach::Path` and `Measure::Reached` take a `Path`: where the walk starts (the subject, the latest Token, or inside a measure the picked occurrence), the relations it follows in order, each with the way its edges are followed (`out` or `in`) and how many times (`once` or `any`), and the tests (`keep`, a list) a reached node must all pass: each of what its own steps reach against what another path reaches, or, with no other path, whether they reach anything. One walker serves every path. It **replaces** the four membership forms of the step before (`Together`, `Group`, `Groups`, `GroupsAfter`), which are deleted with their private per-Token tables: each is now a declaration, checked against a direct count on every layout of a small document. A new combination needs no engine change: the clause read's four order types (`LastClause`, `SecondLastClause`, `LogDistance`, `FirstClause`) equal supplied path declarations over the Clause nodes bit for bit on generated documents, and a count through two relations followed both ways (the Clause nodes that hold a use of a form this one holds) equals a direct count; none needed a variant. The document's sentence membership is one relation a path may name, and a reuse fit over it saves and reopens. The clause read's own writes are another: a declared reuse feature counts the Clause nodes that hold a candidate's uses, is refused until the clause read has written, and follows an edit of one `clause.member` edge (one read consuming what another wrote, rule 2). Tested with a relation the engine has no name for, a relationship-only intervention and an unrelated-edge control. Every declaration is supplied; no named type uses a path, the clause read does not use its declarations yet, and that read is still an experiment that no model carries |
| A sum over what a path reaches | implemented: `Quantity::Sum { over, of }` adds one feature over the nodes a path reaches, each in turn its subject, and `Shape::Reciprocal` is `1 / x`. One reduction, with the path and the summed feature both data. Two of the clause read's five shared-word types are such sums from a Clause node: the count of shared words no other clause holds equals the read's bit for bit, and the sum of reciprocals within four ulps, on 565 clauses of generated documents in which every word links (on that population every bit agreed; the two add in different orders, so that is not promised). The clause read does not use the declarations, and no checkpoint carries a clause read |
| The clause read's word tables as graph relations | implemented: two `Collection` nodes and an edge from each Form in a table, written by the clause read; three more shared-word types are declarations over them (see below). The read still uses its arrays itself |
| The two enums deleted | **no.** The names remain as the spelling of version 3 policies (rule 10). The table from name to declaration is a supplied default compiled into the engine, not model data: two sources for one thing. Exit (DB-62): when every checkpoint with a reuse policy carries its declarations (version 5), the enums and both tables are deleted and a policy without declarations is refused |
| The shifted controls | the one exception: the same declaration read at the neighbouring candidate (`Path::control`). Exit: the owner's decision on the pinned refits (DB-62) |

Differences from the proposal above, each a restriction of this step and not a default:

- **Two reaches are not paths yet.** `Uses` and `Linked` (and `Distinct`) are still read from the
  per-relation tables the frame builds once for a position, because the eighteen named types pick a longest match
  among them and must stay bit for bit what they were. `Uses` is the path `subject, in relation`; `Linked` and
  `Distinct` are paths from every Token, an origin paths do not have yet. Exit: each
  is redeclared as a path with a proof that the values agree and a measurement of the cost, and the variant and
  its table are deleted. **No reach, quantity or measure is added meanwhile**: a need is met by a path (the
  guardian's condition on #419).
- **One walk with `WeightedPath`.** The walk is the graph's (`qlm_block::reads::path`): one step function serves the
  weighted path, which multiplies the weights of the edges taken and refuses routes that disagree, and the
  unweighted reading declared paths use (`path::reached`), which counts every edge as 1. A repeated step is
  Knotrail's bounded walk (`knotrail::walk`), not a loop of ours. `WeightedPath` itself still follows edges from
  source to target and once only: nothing weighted needs the other way or repetition yet, and a repeated step
  with no bound is refused.
- **A path reaches a set.** A node reached along several routes is reached once, and a Token with several targets
  along a relation reaches all of them: that is no longer refused (rule 3). A target of a `relation` that is not
  a Form node still is. An occurrence is picked only among Tokens of the document; any other node there refuses
  the read.
- **Tests, not an expression language.** A path's `keep` is a list of tests, and a reached node must pass all
  of them: a conjunction and nothing more. There is no union or difference of paths and no test inside a test
  (a test's other path has none of its own); the same test twice is refused. A test with no other path asks
  whether its steps reach anything (`meets`) or nothing (`misses`), and it must have steps. `misses` over a
  relation nothing wrote is refused like any unwritten relation, never read as "nothing"; where the relation is
  written, a node with no such edge misses, whatever the reason no edge was written. The order of the tests
  does not change what is kept, but it is part of the spelling: two orders are two declarations with two
  hashes. Every test's steps, and its other path's, count in the path's size, so they spend the path's one
  bound and are charged by the read as the path's own steps are. `same` of the proposal is a test with
  `when: meets`. (27 December 2026: `keep` was one test or `null`; it is now a list, so every policy that
  carries a declared path is spelled and hashed anew. No checkpoint carried one.)
- **A sum is one level.** What a sum adds reads the graph alone: a sum, a product or an engine input inside it
  is refused when the model loads, and so is a sum as a factor of a product. The terms are added in node order.
  Nothing reached sums to zero, which is a value; a relation nothing wrote is still refused; and a reached node
  for which the summed feature is absent makes the whole sum absent (one over zero is absent, never an
  infinity). Every walk of one sum spends one bound: the Token limit times the steps of its path and of the
  summed feature's paths together. That is tighter than a bound for each reached node, and it is what the
  read's cost already charges for those paths.
- **The clause read's word tables are on the graph.** Which words link two clauses and which are common were
  arrays read beside the graph. The clause read now writes each as one `Collection` node (a set the model
  supplied; its provenance names the checkpoint array) with an edge from every Form of the document in it
  (`clause.links`, `clause.common`), at each word start, with its clauses, in one list. A path asks whether a
  Form is in a set with a test of existence. They are derived: a replay writes them again by running the read,
  and an edit of an edge is lost on replay like any derived edit. Within a session an edit stays: a Form is
  looked up once, when the read first sees it, and marked (`clause.listed`), and the read never writes a
  marked Form's edges again. The two nodes are charged to the graph's node allowance and the edges to its
  edge allowance, with the clauses: a read one short of either is refused and writes nothing. A read looks
  only at the Tokens since the read before it (all of them at the first read, and after a Form edit), so the
  sets cost one Token's lookup a read and not a scan of the document. Coverage is every Form the document
  has at the read; a Form made after it has no edge until the next read, so between reads "no edge" does not
  mean "not in the table". Making two nodes in the middle of a session numbers every later node two higher,
  which the evidence of a response reports: the pinned digest of the composed checkpoint in
  `tests/release/frozen.py` was re-pinned for that, with every probability and predicted word unchanged. The lexical writer knows nothing of this:
  the tables are one read's data, not facts about a word.
- **Four of the five shared-word types are declarations; none is deleted yet.** With the sets on the graph,
  `SharedRarity`, `SharedOnce` and `SharedUncommon` equal the read's own arithmetic on 490 generated clauses
  with the fixture's real tables (the count bit for bit, the two sums within four ulps, and every bit agreed
  on that population). `SharedShare` is a product of a count and the reciprocal of a count, and agrees within
  one ulp wherever the sentence shares a linking word; where it shares none, the read divides by one and
  gives 0 and the declaration is **absent** (226 of the 490). That is a difference, not an equivalence: it
  stays hand-written until an absent value has a declared meaning, which would be a general change of its
  own. `SharedLatest` needs a test inside the summed feature against the sum's own subject, a second origin
  (DB-93). The Rust for the three that agree is still there because the read computes its evidence before
  it writes its Clause nodes, and a declaration from a Clause node needs the node. Exit (DB-92): the read
  writes its clauses, then takes its evidence from supplied declarations; the three types' arithmetic and the
  read's own use of the two tables are deleted in that PR.
- **A bounded walk.** One evaluation may follow, for each step of the path, as many edges as the read's Token
  limit, and is refused beyond that. The bound is charged in the read's work and physical cost: once for a path
  that is the same for every candidate, and once for each candidate there can be otherwise (the Token limit, or the vocabulary's width if smaller). The charge is per Token, as the session's allowance is. A path from a picked occurrence
  that follows the order to its end is therefore quadratic in the document where the deleted `GroupsAfter` table
  was linear (measured under **Cost**, on a small document only).
- **Shared and stopped walks.** The declarations a read evaluates for one subject are evaluated together
  (`declared::Shared`, `Frame::values`): each distinct quantity once (two declarations share one when they spell
  it alike), and each read from it by its own shape. A count is walked only as far as its readers tell counts
  apart, which the shapes say: a bin `within lo..=hi` tells apart counts up to `hi + 1`, one with no upper end up
  to `lo`, and every other shape every count; a quantity read by several is walked as far as the furthest
  (`Shape::enough`). The walk's last step then stops once it has reached that many nodes
  (`qlm_block::reads::path::reached_enough`), within one node's edges as well as between nodes; a path with tests is
  walked to its end, since which nodes it keeps is not known until each is tested, and the steps before the last
  are walked to their end. Every value is the one the whole walk gives, bit for bit. Nothing is kept between
  subjects or positions, so nothing needs invalidating. Reuse's seven sentence bins (`SameSentence`, `Gap1`,
  `Gap2`, `Gap3To4` and the three products on `SameSentence` or `Gap1`) are one quantity: one walk per candidate,
  of at most six edges where seven walks each went to the open sentence. **Refusal moves with it**: a walk is
  refused when the edges it needs exceed its bound, so a bin whose whole walk would be refused, but whose answer
  is decided within the bound, is now read (tested at the limit, exact and one more). Read together, a quantity
  has the bound it has alone and is walked as far as its furthest reader, so a set of declarations is refused
  exactly when one of them alone would be. **The charge is unchanged**: the read's work and physical cost are
  bounds declared from the policy (Tokens, steps, candidates), not a meter of edges followed, so following fewer
  edges does not lower them; `Frame::followed` counts the edges followed, as a measurement only.
- **A boundary Token is not a use.** An edge of a `relation` at an END Token is not counted: END Tokens are no
  candidate's uses. This is silent, and it is the END convention again (DB-70). A path does count them: an
  END Token is reached like any other.
- **No `same` comparison.** "The candidate's latest use is the Token one step back" is declared as the distance
  from that use to the pending position along the order, binned at one. It compares occurrences, not forms.
- **The open sentence is an origin.** A path may start at the open sentence (`Origin::Open`): the last Sentence
  in sentence order (`sequence.next_sentence`, from each Sentence to the one begun after it), which is where the
  pending position is. The named types that counted END Tokens are paths along the sentences: the Tokens of the
  open sentence (`open, in_sentence in`), and the sentences begun after an occurrence's own (`picked,
  in_sentence out, next_sentence out any`). `Segment` and `Boundaries` are deleted (DB-70); before they were,
  the two were equal bit for bit at every position of 300 generated documents. The pending position has no node:
  one would renumber every later node.
- **Two outcomes, not four.** A feature gives a value or absent. A walk that cannot be completed (an unread
  relation, an unprepared match, a missing engine input) is an error and never a number. `waiting` is not
  implemented: a Token whose word is not known still matches nothing, as before.
- **An unregistered relation is refused when it is read**, not when the model loads: the working graph has no
  schema to check a name against at load. It is refused only where there are Tokens: before the first Token
  nothing has written any relation, and there is nothing a misspelt name could hide.
- **The demand is still the operator's.** A policy that reads a match gives the trace-back limit (`run_limit`), as
  before; there is no separate declaration of a demand.
- **No invalidation records.** The frame is rebuilt at every position, as the reuse read's scan was.
- **Cost.** Work and physical bounds are those of the old read, plus one pass and one node per Token for each
  relation a declaration adds, the edges its paths may follow (above), and one value per candidate for each
  declared feature. Paths against the tables they replaced, one feature at a time on a generated document of 200
  Tokens with four candidates (release build, best of five, one machine, not a controlled measurement): the read
  without declarations took about 11 microseconds a position; the four deleted forms added 4 to 7; the same four
  as paths add 4 to 12 (the candidate's uses kept by a test is the dearest, about twice what it was). A document
  with many candidates is not measured, and a fit over a corpus through paths is not either. One measurement, not a
  controlled one: replaying the pinned `reuse` refit (400 stories, 51,947 positions) took 195 s of CPU through the
  declarations and 181 s with the old arithmetic, minutes apart on a heavily loaded machine, with the same peak
  memory (4.9 GB). A 30 s sample of that refit's process puts the evaluator (`Frame::read`, `Frame::value`, the
  group lookups and `Reuse::prepare`) at about 2% to 3% of the samples that were on a processor; the dot product,
  `exp`, the fit's credit step, hashing and writes take most of the rest. So the difference above is mostly the
  machine's load, and building the named declarations once per policy (tried, with no measured gain) is not owed.

## Place in the architecture

| | Decision it performs |
|---|---|
| Feature | Address: it finds and measures what is relevant to an anchor |
| Scorer | Select: it weighs alternatives that Extend produced |
| Gate | Select: it decides whether a proposal opens. Commit stays the write list's; Retain stays the retention policy's |

The five questions of the principles, section 5:

1. **Element.** Addressing (features) and selection (scorers, gates).
2. **Shared state.** Features read the working graph and model rows only. Results that later steps need are
   written back as references. No private store, no private copy of the token stream.
3. **Common contracts.** Walks are `WeightedPath`; scoring enters `Selection`; nothing executes outside
   `qlm_program::exec`. No new gate family: the two gate forms are the ones that exist.
4. **Learning.** One shared Rust fitter in the native fit path, from the first fit. It fits its own loss (penalised
   likelihood of the gated proposal, as the reuse fit does today). No new credit through a frozen readout.
5. **Generality.** No declaration names a benchmark, and the evaluator has no per-read branch.

## First test: reuse

Bit-identical re-expression shows the vocabulary is expressive enough. It does not show the list went away. The test
therefore has four parts:

1. **Re-express.** Reuse's path types and gate inputs become declarations and inputs, with bit-identical scores,
   evidence and work charges, or a stated difference.
2. **Travel in the checkpoint.** The declarations are in the model. No Rust table or default supplies them, and both
   enums are deleted.
3. **Add by data alone.** A feature that was never in the enum is added with no engine change, and removing its
   relation moves the prediction in the predicted direction, with an irrelevant-edge control.
4. **No special case.** Nothing in the evaluator exists for one reuse variant.

First reading of the mapping, to be checked against each evaluator before code:

| Today | As a declaration or input | Open |
|---|---|---|
| `SameSentence`, `Gap1`, `Gap2`, `Gap3To4` | candidate, path to its latest use, `nearest` along Sentence membership, binned | |
| `Uses2`, `Uses3To4`, `Uses5Up` | candidate, path to its uses, `count`, binned | |
| `LogDistance` | candidate, latest use, `nearest` along the order relation, `ln(x)` | the code is `ln(length - last)` with no `1 +`; `ln` and `ln(1 + x)` need not agree in the last bit, so the exact shape is used |
| `LastWord`, `PreviousWord` | two anchors, `same`: the candidate's latest use is the Token one, or two, steps back | a same-form test is wrong: after "that that", the form two back matches but the latest use is one back |
| `CopyRun`, `RunCrossesEnd` | pending position, path along `occurrence.match`, followers whose form is the candidate, `max` | the model must declare the demand |
| `Rarity`, `BaseLogp` | engine inputs | |
| `RaritySquared`, `RaritySameSentence`, `RarityGap1`, `BaseLogpSameSentence` | declared pairs (`RaritySquared` is `Rarity` paired with itself) | `BaseLogp`'s support is the base row at this position; it is invalidated when that row is |
| Gate: `Constant` | the gate's bias | |
| Gate: `NativeOdds`, `NativeOddsSquared` | engine input, with the signed-square shape | |
| Gate: `DistinctWords` | pending position, path to the document's forms in use, `count`, `ln(1 + x)` | check which relation gives this |
| Gate: `Position`, `SentenceStart` | pending position, `count` along the order relation within its segment; `exists` | |
| Gate: `LongestRun` | pending position, path along `occurrence.match`, followers whose form is a candidate, `max` | the filter must exclude END, the unknown row and unresolved Tokens |
| `CopyRunShifted`, `RunCrossesEndShifted` | not features: controls | see below |

- **The shifted controls** take the next form in order of first active occurrence (the enum's comment says node
  order and is out of date). They took part in frozen copy-run fits, and two of the nine pinned refits in
  `tests/release/refits.py` (`2-full` and `7-control_b`) replay them. Retiring the controls as engine variants drops
  those two from the release audit. **That is the owner's decision, and this note does not make it.** Until it is
  made, the controls stay, expressed as declarations over a reassigned relation if that is possible, and otherwise as
  the one named exception with an owner and an exit test.
- **Existing checkpoints (rule 10).** Reuse is `occurrence_read` version 3, and its policy is hashed into the
  checkpoint id. Rule 10 says `main` must load every format 3 checkpoint that is not historical. So before the old
  form stops loading, each format 3 checkpoint with a reuse section is either made historical first (a verified
  archive tag and artifacts stored outside the engine), or it still loads. No delivered model holds one (DB-62), so
  the expected answer is to archive them, but the list must be made and the owner must agree it before code. Once a
  checkpoint is historical, the old form is refused with a typed reason. An explicit command may write a new
  checkpoint with declarations and a new id, recording the old id as its parent. Nothing is translated silently at
  load.

Then the copy experiment: a scored-occurrence read built only from declarations, compared with the copy read on
held-out text, with abstention, origin filtering and causal interventions.

## Open questions

1. **Declaring a demand.** Where the model says which relation to prepare and to what depth (section 5).
2. **Reductions over another feature.** Closed on 27 December 2026: the clause read needs one, the engine owner
   withdrew the objection, and one level is allowed (a sum over what a path reaches; see **A sum is one level**).
   A reduction that returns the chosen node, which Guardian also proposed, is not built: nothing needs it yet.
3. **Cost.** A declared walk may cost more than a hand-written loop. Measure time and peak heap before any deletion,
   and keep a justified fast path only with a parity test.
4. **Fitted weights.** Weights fitted under hashed keys (numeric) cannot be ported. They need a refit, so the numeric
   read is not the first test.
5. **Plural forms at ingestion** come after the reuse test (section 5).

## Not proposed

No new crate, no new register, no capability-specific section, and no change to Knotrail. Structural walks stay on
`WeightedPath` and the Knotrail visitors it already uses.
