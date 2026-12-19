# DEL4 unification plan (single, authoritative)

**18 December 2026, engine owner.** This is the one implementation plan for DEL4 unification. It replaces the
per-mechanism sequencing in the review of 18 December (`qlm-archive/experiments/engine-review-2026-12-18/REVIEW.md`,
section 4), which it absorbs. Its basis is the owner's ruling: integration is the work itself, not a step after every
mechanism is finished.

## Rules

1. **Contracts first.** Six shared contracts (below) are built or completed first. Every mechanism becomes a consumer
   of them. No new mechanism is merged outside a milestone of this plan.
2. **Every PR names its milestone** and answers three questions: what it unified, what it removed, and which
   architectural debt it eliminated. A replacement deletes what it supersedes in the same PR, with its callers
   migrated and the surviving production path verified (owner, 19 December 2026). A later deletion milestone never
   justifies landing a parallel implementation. The deletion table below lists **inherited** debt (already on main),
   which stays visible until removed; a PR that would **introduce** a parallel path is rejected before merge.
3. **One owner per stream** (below). The architecture guardian reviews every stream
   independently and may block. Delivery integrates the streams into one candidate, `DEL4-cand`, rebuilt from main
   after each milestone merges.
4. **B2Y is the reference to beat, not the specification.** Mechanical refactors pass parity gates. Semantic
   replacements pass causal and quality gates against B2Y.

## The six shared contracts

| | Contract | One implementation | State today |
|---|---|---|---|
| C1 | **Write.** Every graph change is data in one plan, applied all or nothing, budget-checked first. New nodes are scoped to the settlement that creates them | `cycle::writes::apply_writes`, `GraphWrite`, `Place` | Node creation and settlement scoping are in #213 (scoping fixed at `e9512031` and independently tested; unmerged). The identity and pending writes are in #219 (draft), which lands only with its production migration (DB-12). Most producers still call `add_node` directly |
| C2 | **Versioned relation.** One form for any relation whose value changes over time: an active edge, ordered history, retirement with a reason, dependency pins | `slots::versions` and `slots::retention` | The slot form is on main and in #215. Effects keep their own `version_of`/`state_of` chain. The production slot write overwrites (`replace: true`) |
| C3 | **Identity.** A mention resolves to every candidate node (occurrence, Entity or Result) with its weight. Never by word, never the first match | none yet | `entity()` takes the first node carrying the word (LI-1). Quantities link to nothing (LI-2). D2's held-Result identity (#217, draft at 0b533b63) is the first instance; it moves to the one `GraphWrite::Identity` form agreed on #218 before it merges |
| C4 | **Decide.** The five decisions over the graph: Address, Extend, Select, Commit, Retain. Retain and Commit go through `is_held` and a typed commit reason | `cycle::selection`, `Address`, `is_held` | Not unified. #199 shares the reduction arithmetic only; the decisions still made outside the shared contract are listed in `status.md` (condition 3). Deferred commitment is in draft (#216). Commit has no reason type yet. Seven readers are outside `Address` (E5) |
| C6 | **Eligibility.** Historical truth and current eligibility are separate: `is_eligible` is computed over `DEPENDENCY` and, for versioned relations, `versions::is_current` (the one definition of a current version); never stored as a flag. As-of reads skip it | `cycle::selection::is_eligible` | In #216 (Q-systems): a mention edit stamps the mention and makes stale derivations ineligible. Version-specific eligibility comes with S1 |
| C5 | **Execute.** One driver for every transformation | `cycle::run_cycle` | `invoke_step` and `effects::apply` are separate entries, and errors are `String` |

## Streams and milestones

Each milestone lists what it depends on, what it replaces or deletes, and how it is accepted.

### E: engine convergence (owner: the engine convergence session; confirmed by the owner, 18 December)

| ID | Milestone | Depends | Replaces / deletes | Acceptance |
|---|---|---|---|---|
| E1 | C1 complete: settlement-scoped `Place::New`; quantity, Goal, Result, effect, constant and token-graph producers return write lists | none | deletes direct `add_node` in production producers (17 sites) | every push's writes are in `last_writes`; the guardian's #213 tests (two settlements in both orders; invalid local reference; late budget refusal leaves nothing); zero differences on the frozen gates |
| E2 | Typed errors from `run_cycle`, `Transform`, `Operator` up to the session boundary | none | deletes `map_err(to_string)` (41 sites) | every refusal matched by variant in a test |
| E3 | C5: `invoke_step` and `effects::apply` run on `run_cycle` | E1, E2 | deletes both entries | a parity test against each before deletion |
| E4 | One `logsumexp` (defined at all −∞), one decay | none | deletes the duplicates in `readout`, `invoke/enumerate`, `readout/rows`, `evidence_read/compute` | zero differences, or a declared refit |
| E5 | The seven readers outside `Address` move onto it, and the decisions outside `Selection::apply` (exact memory, mask evidence, the evidence read, spelling, the derivation softmax, the counted gate's λ) go through the shared decision contract | E1, D2 | each reader's private addressing; each private decision | per reader: same input gives same distribution (mechanical) or a declared semantic delta; Extend and Retain decided independently under equal immediate support (two candidates with equal scores, one extended and the other retained) |
| E6 | The standalone `SlotSession`, `SpellSession` and `ValueReadSession` are retired as semantic stores: a composed session's graph is the only state | E3, S1 | the standalone sessions (Python callers to `qlm.transitional` with an exit test, or removed) | no production or Python caller holds state outside the composed graph |

### S: semantic graph (owner: the semantic graph session, named by the owner; S2's resolver contract is published on this PR first)

| ID | Milestone | Depends | Replaces / deletes | Acceptance |
|---|---|---|---|---|
| S1 | C2 for every changing relation: production slot writes through `commit_binding` and retention (#215); effect state chains on the same form; time as an attribute, weight as strength (LI-8) | E1 | deletes `replace: true` slot overwrite, `move_slot`'s hand rollback, effects' private chain | current and as-of reads after replacement; retirement at the bound with a reason; edit and inverse bit-exact |
| S2 | C3: one resolver from mention to weighted candidates, writing the identity edges at mention time | E1, S1 | deletes `entity()` first-match reads (LI-1) | LARQL I1 to I7, asserted on node ids; two Toms through ordinary text |
| S3 | Quantity occurrences linked to holder, unit and event (`role:<i>`) at mention time; the numeric read takes its frame from Sentence and mention nodes | S2 | deletes the string reconstruction of `QuantityState` in `frame_state` (LI-3) and the silent text fallback (F-1: a typed refusal or provisional mentions) | the same input at two budgets gives the same mention set or a typed refusal; Lily/Tom ownership is one relation that slots, arithmetic and history all read |

### Q: Q-systems (owner: the Q-systems session, which holds #216, #217 and D2 to D4; LARQL for research controls)

| ID | Milestone | Depends | Replaces / deletes | Acceptance |
|---|---|---|---|---|
| D1 | Deferred commitment (#216) | none | deleted the offer-time commit | guardian's causal regression; exact-revision qualification |
| D2 | Consume held alternatives (#217) | D1 | deletes the `said_result` argmax (LH-7) | guardian's acceptance: an identity-sensitive downstream prediction follows the weaker witness when one relation changes, then reverses; witnesses protected by downstream holders; cycle checks across identity links |
| D3 | Learned reweighting: the 1% → 99% reversal on production input with acquired parameters | D2, L1 | retires the test-only operator as evidence (it stays as a control) | trace and four hashes; across neutral words and a sentence boundary |
| D4 | Suspended computation: a pending relation with a missing input waits and resumes when it is bound | D2, S2 | deletes the "offer only when supported" gate on pending operands | delayed binding test; independent retirement; bounded execution with no silent fallback |
| C4-commit | Commit with a typed reason (`Resolved`, `Sole`, `Asserted`), thresholds as checkpoint data, logged | D2 | none | the evidence requirements in `deferred-commitment.md` |

### L: learned navigation (owner: to be named by the owner; mid-training and LARQL for acquisition)

| ID | Milestone | Depends | Replaces / deletes | Acceptance |
|---|---|---|---|---|
| L1 | ROLE-ADDRESS-001 read: a graph-address read over path types (relation, direction, scope, version) fitted on the independent acquisition population | S3 | deletes the pooled operand mean (LI-4) and the string role flags (LI-3) | ROLE-ADDRESS-001 primary rule: Tom/Lily reversed with the words fixed; sham and irrelevant edits move nothing |
| L2 | Gate from addressed paths | L1 | deletes the word-keyed default `gate_key` (LI-5) | with the same words, removing only the role edge closes the gate |
| L3 | Comparison on the stored slot class; continuations keyed by the node read | S1, L1 | deletes the embedding-cosine reclassification (LI-6) and word-keyed continuation counts (LI-7) | re-class one edge: only that entity moves |
| L4 | Capability selection by address: a composed session reads `capability-address/1` | L1, E5 | deletes the `PolicyError::MissingSymbol` stop and the `op_symbols` requirement | a newly acquired capability with an unseen symbol is selected and executed on ordinary input |

## Critical path and parallelism

```
E1 ──► S1 ──► S2 ──► S3 ──► L1 ──► L2, L3 ──► DEL4-cand quality gates against B2Y
 │                    │
 │      D1 ──► D2 ────┴──► D4
 │              └────────► D3 (needs L1)
 └──► E2 ──► E3        E4 (any time)
```

E1 blocks most of the plan: it is engine convergence's first work, and S starts once its write contract is settled. D1 and D2 finish in parallel, because their contracts
(`is_held`, identity edges) shape C3 and C4. L1's acquisition population and fitting protocol are prepared now, with
mid-training and delivery, so L1 can fit as soon as S3 lands.

## Deletion table (inherited debt only)

The one register is `status.md`'s debt-burndown register (DB-1 to DB-35); this table maps each milestone to what it deletes. Every row is debt already on main. A PR that adds a parallel path is rejected, not listed here.

| Mechanism | Deleted at | Condition |
|---|---|---|
| offer-time commit | D1 | removed in #216's draft; counted as deleted only when #216 merges |
| `said_result` argmax | D2 | removed in #217's draft (0b533b63); counted when #217 merges with D2's acceptance passed. LH-7 stays open until a downstream relationship-only reversal passes, with both dependencies live and no rerun of the original derivations |
| direct `add_node` in producers | E1 | every producer returns writes |
| `map_err(to_string)` at contract boundaries | E2 | typed errors to the boundary |
| `invoke_step`, `effects::apply` | E3 | parity against `run_cycle` |
| duplicate `logsumexp` and decay | E4 | zero differences or a declared refit |
| `replace: true` slot overwrite, `move_slot` rollback, effects' version chain | S1 | all changing relations on C2 |
| `entity()` first match | S2 | the resolver has no remaining caller gap |
| `QuantityState` from strings; `Source::Text` fallback | S3 | mention-node frames; typed refusal |
| pooled operand mean, string role flags | L1 | ROLE-ADDRESS-001 passes |
| word-keyed default gate | L2 | the gate passes from addressed paths |
| cosine reclassification, word-keyed continuations | L3 | the stored-class test passes |
| test-only deferred operator as evidence | D3 | the learned reversal passes |
| each reader's private addressing and decision | E5 | per-reader parity or declared delta |
| standalone `SlotSession`, `SpellSession`, `ValueReadSession` | E6 | no caller holds state outside the composed graph |
| `PolicyError::MissingSymbol`, `op_symbols` requirement | L4 | an unseen-symbol capability is selected |

## The six DEL4 conditions and the milestones that close them

| Condition | Closed by | Outstanding, not yet owned by a milestone |
|---|---|---|
| 1 one authoritative graph | S1 (history on the graph, not only through replay), E1 | the standalone array path's missing token graph |
| 2 one execution model | E1, E2, E3 | none |
| 3 one addressing and selection framework | E5, D2, C4-commit, L1, L2 | distribution steps in a fixed order with a beam of one |
| 4 no independent semantic stores | E6, S1, S2 | `ComposedSession.policy` mutable selector state (audit) |
| 5 traceable and causally editable | S2, S3, D2 | the evidence gaps listed under "Traceability gaps" in `status.md` |
| 6 capabilities acquired without engine change | L4 | none once L4 has an owner |

L4: capability selection by address. A composed session reads the fitted `capability-address/1` section, so an admitted capability is selected without a fitted `op_symbols` entry. Deletes the `PolicyError::MissingSymbol` stop (`quantity/scorer/mod.rs`). Acceptance: a newly acquired capability with a symbol no checkpoint has seen is selected and executed on ordinary input. Borrowing `ADD` does not count.

Each condition counts as met only when every milestone that closes it has merged and its acceptance has passed. The counts below are kept beside the conditions, never in place of them.

## Evaluation: three arms (owner, 19 December 2026)

DEL4 is tested on its own merits, not on how closely it reproduces B2Y.

| Arm | Purpose | How it runs |
|---|---|---|
| B2Y frozen | The historical baseline | its frozen package and engine, unchanged |
| DEL4 native | The unified graph architecture | the current engine and the DEL4 checkpoint |
| DEL4 ablated | Which mechanisms contribute | the same engine and checkpoint, with one mechanism removed per run |

**Ablation without flags.** An ablation is never an engine switch (the guardian blocks unjustified flags). It is
either checkpoint data (a policy or budget the checkpoint declares: no retained alternatives, commit at once, no
identity candidates beyond one), or a graph intervention through the public edit API (identity edges removed,
relations reversed). Each ablation names the mechanism, the data or edit that removes it, and the prediction that
should move.

**Measures**, each on every arm with the four hashes (checkpoint, engine binary, configuration, population):
- language modelling (held-out loss) and generation quality;
- semantic identity and relationship binding (LARQL I1 to I7, ROLE-ADDRESS-001, the S2 namesake tests);
- multi-step reasoning and computational reuse (execution counts, shared computations);
- deferred resolution and recovery from ambiguity (the D3 reversal on production input);
- generalisation to unfamiliar compositions;
- memory and execution cost (nodes, edges and time per token);
- capability acquisition without engine change (L4).

**A worse number is evidence, not a reason to revert.** Where DEL4 is worse, find out why, improve the
architecture and measure again. An old mechanism is never reinstated to recover a score.

Delivery owns the runs. Each stream supplies the ablation for its own mechanism.

## Scorecard (recorded on `status.md` at each merge)

The register's counts are the measures:
- open lost-identity entries (LI, F) and lost-history entries (LH);
- execution entries, versioning forms and private semantic stores;
- word-keyed semantic decisions and silent fallbacks;
- duplicate primitives;
- production decisions that are graph-addressed;
- causally verified graph dependencies.

Every merge updates them, so each step is visible as a shorter list.
