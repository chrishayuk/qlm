# Declared features, scorers and gates (proposal)

Status: a design for review by the engine owner and Guardian. No code implements it. It covers steps 3 and 4 of the
owner's order of 26 December 2026 and states what steps 5 to 7 need from it. It adds no register: the debts it
answers are DB-81 to DB-90 and the rows named below.

## The problem

What a read may look at is a closed list in Rust, one list per read. Adding an input means editing the engine.

| Read | Closed list | Where |
|---|---|---|
| Reuse | 20 path types (`Path`) and 7 gate inputs (`Input`) | `occurrence/reuse.rs`, `occurrence/gate.rs` |
| Numeric | 6 address families (`ADDRESS_FAMILIES`), 15 flags (`Flag`) | `compose/numeric_step/address.rs`, `quantity/scorer/templates.rs` |
| Copy | 4 fixed gate features | `copy_read/params.rs` |
| Slots | Scoring formula and floor in code; writes follow fixed rules | `slots/read.rs`, `compose/rules.rs` |

Several variants also encode language: "the sentence before the last", "the last two words", "three to four sentences
back". Principle 1 of "Where code goes" puts such knowledge in model data.

## What already exists

- **A path whose relations are data.** `qlm_wgraph::path::WeightedPath` follows named relations in order, multiplies
  edge weights, and returns its support (`PathTrace`).
- **Addressing with declared operands.** `qlm_wgraph::policies` scores candidates from a `Query`, `Keys`,
  `Candidates` and a `Kernel`.
- **One selection.** `cycle::selection` applies a gated proposal with a declared `Reduction`.
- **A counted gate.** `CountedGate` maps a key of binned values to a weight with back-off.
- **Seven policy groups in format 3**, all required and all null today. The engine refuses any non-null group as
  unread (`del4-native-format.md`).
- **Declared wiring of programs.** `graph_calls` names, per use, a program, ordered sources and a view.

## Proposal

### 1. A feature is a declaration

A feature is model data with five parts. The engine has one evaluator for all of them.

| Part | Meaning | Values |
|---|---|---|
| `anchor` | Where the walk starts | the pending position, a candidate, operand *i* of a derivation |
| `path` | Relations to follow, in order | relation names, as `WeightedPath` takes them |
| `where` | Which reached nodes count | node kind, origin modes, causal only |
| `reduce` | How reached nodes become one number | `exists`, `count`, `sum`, `max`, `nearest` (order distance), `value` (a named attribute or dense column of the single node reached) |
| `shape` | A supplied transform | identity, `ln(1 + x)`, signed square, bin edges |

A feature that reaches nothing is **absent**, which is not zero. A consumer states what absence means for it.

The reductions and shapes are a closed set in Rust. That is machinery, as the ALU's operations are. Which relations
are walked, from where, and what is counted are data.

### 2. Scorers and gates name features

- A **scorer** is a list of (feature, scale, weight). It gives a log score to each candidate and enters selection as a
  `Reduction::LogScore` proposal.
- A **gate** is a list of features and one of two fitted forms: logistic (bias and weights) or counted (bin key into a
  `CountedGate`). It decides whether and how strongly a proposal opens.

Two reads that name the same feature share one evaluation at a position (rule 4).

### 3. Evaluation contract

- **Charged.** Every edge inspected debits the step allowance, with exact and one-short limits. A refusal is typed.
- **Deterministic.** Candidates and reached nodes are visited in graph order; sums use the pairwise reduction.
- **Witnessed.** A feature returns its support, so evidence shows which relationships produced a value, and an edit
  to one of them invalidates the value.
- **Causal.** No feature may reach an observation later than its anchor.
- **Identity.** A declaration has a content id. A step's identity includes the ids of the features it reads.

### 4. What ingestion must provide (step 3)

A feature can only walk relations that are on the graph. Today some are written only when a gate opens (numeric
mentions, `offer.rs`) and some are never written and are recomputed from tokens (sentence membership for the scorer,
`quantity/scorer/document.rs`).

Ingestion should write, for every observed token and regardless of any gate: order, sentence or segment membership,
resolved form, and origin. It must not interpret: no "question", "unit" or "subject" at ingestion. Those are
relations for a learned write proposal to add (step 5).

### 5. What steps 5 to 7 need from this

- **Write proposals (step 5).** A proposal scores candidate triples (holder, relation, value) with a scorer and opens
  them with a gate. So an anchor must be able to be a *candidate triple*, and `where` must be able to test a
  relation's name. The result is a `GraphWrite`, settled by the existing write list.
- **Programs over typed references (step 6).** A program's operands should be chosen by the same vocabulary: an
  anchor and a path yield ordered node references. The `views` of `graph_calls` (index, link, payload, value) then
  become paths, and a program's outputs become proposed triples.
- **A generic section (step 7).** One section, admitted by format 3, holds features, scorers, gates, and what each
  feeds. The existing null policy groups are where a read's use of search, versions, identity, commit, wake and
  retention is declared. A read is admitted when every group it uses is read by the engine.

## First test: reuse, with no behaviour change

Re-express the reuse read's 20 path types and 7 gate inputs as declarations, and delete both enums.

| Today | As a declaration | Needs |
|---|---|---|
| `SameSentence`, `Gap1`, `Gap2`, `Gap3To4` | candidate, path to its latest use, `nearest` in sentences, binned | sentence membership on the graph |
| `Uses2`, `Uses3To4`, `Uses5Up` | candidate, path to its uses, `count`, binned | exists |
| `LogDistance` | candidate, latest use, `nearest` in tokens, `ln(1 + x)` | exists |
| `LastWord`, `PreviousWord` | pending position, one or two steps back, `exists` on the candidate's form | exists |
| `CopyRun`, `RunCrossesEnd` | candidate, the match-span relation, `max` | exists (`Runs`) |
| `Rarity`, `BaseLogp` | candidate, `value` of a model row or of the base distribution | a declared source for a row value |
| `RaritySquared`, `RarityGap1`, ... | products of two features | a product shape, or a declared pair |
| `CopyRunShifted`, `RunCrossesEndShifted` | not a feature: a control | stays a test-side control |

The "Needs" column is a first reading of the enum documentation, not yet checked against every evaluator.

Acceptance: bit-identical scores and evidence on the reuse tests and its frozen populations, identical work charges
or a stated difference, exact replay, and an intervention that removes one relation and changes exactly the features
that walk it.

Then the copy experiment (step 8): a scored-occurrence read built only from declarations, compared with the copy read
on held-out text, with abstention, origin filtering and causal interventions.

## Open questions

1. **Products of features.** Several reuse paths are products. A product shape keeps the set closed; a general
   expression language does not. This proposal allows only a product of two named features.
2. **Row values.** `Rarity` and `BaseLogp` read model rows and the base distribution, which are not graph
   relations. They need a declared, typed source, or they stay engine inputs.
3. **Cost.** A declared walk may cost more than a hand-written loop. Measure time and peak heap before any deletion,
   and keep a justified fast path with a parity test (owner ruling of 26 December).
4. **Fitted weights.** Weights fitted under hashed keys (numeric) cannot be ported. They need a refit, so the numeric
   read is not the first test.
5. **Who fits a gate.** The copy gate has no Rust fitter today. A declared gate needs one shared fitter.

## Not proposed

No new crate, no new register, no capability-specific section, and no change to Knotrail. Structural walks stay on
`WeightedPath` and the Knotrail visitors it already uses.
