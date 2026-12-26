# The cycle

**ONE bounded cycle** — address → read → transform → write → re-address — common to acquired capabilities, semantic
effects and statistical (dense) transformations. It is not a separate reasoning subsystem: every kind runs under the
same driver, over the same working graph, with the same budgets, regions, templates and goal tests. Engine requirement
R11c; review compromise 2 ([review-2026-12-08.md](review-2026-12-08.md)). Code: `qlm_block::cycle`; Python:
`qlm.capabilities.run_cycle`, `DenseMap`.

## Shape

- **`Transform`**: one step kind. It *proposes* (log-probabilities normalised within its kind) and *applies* (writes
  its Results into the region the driver opened). Three implementations:

  | kind | transform | op id | outputs (in order) |
  |---|---|---|---|
  | Invoke | `InvokeTransform`: `invoke_step`'s logic (address, arity / domain / definedness filter, counted binding, reuse, constants, exact execution) | the capability's content id | one Result node (`derived_from` the operands in slot order; provenance Acquired) |
  | Effect | `EffectTransform`: `effects::apply_versions_counted` | the effect's content id | an update: the new state nodes in role order, `Keep` roles omitted (the Event node is written, not an output); a query: its Result |
  | Dense | `DenseTransform`: a `DenseMap` (`linalg::Matrix`) from one dense type to another | the map's content id | one NEW Result node carrying `x · M` (never in place; `derived_from` the operand; provenance Statistical) |

- **`run_cycle(g, t, goal, inputs, constants, transforms, test, cfg, cancel)`**: the driver owns the beam, budgets,
  regions, templates, goal tests, deduplication and determinism. At most one transform per kind.
- **`run_cycle_scoped(..., scope)`** (Python: `run_cycle(..., scope={"keep": n, "region": budgets})`): the same cycle
  inside ONE outer region (`scope.region`). When it ends, only the best `scope.keep` ACCEPTED chains are committed:
  every step's Results, Event nodes and state versions (and what they were derived from inside the region).
  Everything else is released: continued derivations, sibling state versions, rejected evidence. The outcome reports
  only the kept chains (under their committed ids); rejection records keep `results: None`. A refused outer commit
  keeps nothing, status `Full`; an error discards the outer region.
- `invoke_step` remains as a thin wrapper over the same enumeration (`invoke::enumerate`) as the cycle's COUNTED
  binding, so its callers, tests and Python are unchanged. The exhaustive binding (below) does not use it.

- **The invoke address** is the caller's explicit choice: its own `Scorer` (a score function or vector), or the
  graph-addressed one, `capability_address::CapabilityAddress::cycle_scorer` (an `AddressScorer`, for `invoke_step`,
  `score_graph`): a fitted counted table that reads the Capability nodes' candidates, the graph and the derivation
  ([capabilities.md](capabilities.md)), named by the table's content id. Python: `run_cycle(..., invoke={...,
  "address": CapabilityAddress})`.

## Scoring

Every transform's scores pass one contract, `cycle::Scorer` ([selection.md](selection.md) for what follows them):
- `when()` says when it scores: `StepScore::Proposal` (before application) or `Executed` (after, all children of a
  depth at once). A search scores at one time; a scorer for the other time is refused before anything runs
  (`SearchError::ScorerWhen`), and a scorer called at a time it does not score at refuses (`ScorerError::WrongCall`).
- `score` gives one score per op asked for. One check (`cycle::check_scores`, through `score_checked`) takes every score
  before it can reach a probability: the count, and at proposal no NaN or +inf (-inf masks an op), after execution
  every score finite. The numeric read's policy hook passes its records' first scores through the same check.
- `identity()` names the model data that scored (`PolicyIdentity`): a checkpoint section's content id (`Section`: a
  fitted capability address, the read policy), `Fixed` (nothing fitted: the distribution-step chain scores 0), or
  `Caller` (a closure, a score table or a Python callable: untracked). A read records it with its derivations.
- **Evidence** (S2.2e-2, the numeric read): a derivation's score and its terms are one arithmetic
  (`quantity::scorer::Evidence`): the earlier Result's score, plus the sum of its template bucket weights, plus each dense
  term, in that order. `Evidence::check` verifies a score bit for bit. Rows for fitting (req 40, `invoke_rows` with
  `EvidenceCaps`) carry every candidate's terms, rebuilt from the Result tree on the graph by a fresh copy of the read's
  own policy, with the exact pooled vector once per source sentence or question. The row cap counts all returned
  word starts. Rust callers receive a typed `RowsRefusal`. Candidate probabilities must match the graph bit for bit.
  The graph stores probabilities only. This check cannot distinguish a common shift, a singleton score change
  or a difference lost to softmax underflow.
- Errors are typed (`ScorerError`, `PolicyError`) inside the driver; `propose` and `run_cycle` still return `String`
  (follow-up by 18 Dec 2026, S2.2e-1 review m2, n2–n7 and q1–q2).

## Searches

How the driver searches is declared data, `cycle::Search` (principles.md: families differ only as declared policy data).
Only the named searches exist; each has a content id (`Search::content_id`, its strategy), and a run is named by its
whole configuration (`CycleConfig::content_id`: the search and every bound), so two runs that differ in any bound have
different ids.

| | `Search::PROPOSAL` | `Search::EXHAUSTIVE` |
|---|---|---|
| used by | invocation, effects, dense maps, the distribution-step chain, Python `run_cycle` | the numeric read's derivations (`quantity::derive_on_graph`) |
| cut (`Cut`) | `Applied`: at most `beam` proposals applied per depth, best first | `Parents`: every proposal applied, in enumeration order; the best `beam` continued children are the next depth's parents |
| scored (`StepScore`) | `Proposal`: by each transform's log-probabilities, before application | `Executed`: by the transform's scorer, after execution, all children of a depth at once; needs exactly one transform |
| dedup (`Dedup`) | `Template`: one candidate per template id, before the cut | `None`: every candidate kept (equal templates are distinct derivations of the reference) |
| a failed graph write (`OnStateRefusal`) | `Refuse`: refused and counted, the cycle goes on | `Fail`: the cycle fails (`SearchError::StateWrite`); nothing is dropped silently |

**Bindings** (`cycle::Binding`) of the invoke transform: `Counted` (the address scores capabilities, `invoke::enumerate`
binds them, the counted bounds apply) or `Exhaustive`. Exhaustive binding offers every binary operation, in a stated
order: at the first step, each ordered pair (i, k) of distinct inputs × each operation; at every later step, the
derivation's last Result with each input no step of it has used (ascending) × each operation × both orders (the Result
first, then the input first). An optional `ResultBound` refuses a result above `max_abs` from a stated depth on.

**Refusals.** One rule classifies an application (`Invocable::classify`): a value, or refused as spent, a step or bit
bound (`RefusalReason::Bound`), a result bound (`RefusalReason::ResultBound`) or invalid (a zero divisor: never a
derivation). `CycleOutcome.bound_refused_by_kind` counts the caller-bound refusals (step, bit), not the result bound.
The driver's own refusals are typed (`SearchError`).

## Semantics

- **Re-addressing.** Each step re-reads its operands from the CURRENT graph: the cycle's inputs, its constants, and the
  Results of earlier steps of the SAME derivation. Another derivation's Results are never operands.
- **Trees, with joins.** A step may read earlier Results (a chain), several of them (a join, `f(r0, r1)`), or start a
  new independent branch from inputs and constants only. Branches per derivation are bounded by `max_branches` (1
  means every step after the first reads its own derivation). An **accepted** derivation is **connected**: every
  step's output is read by a later step, or is the final result. An Accept on a derivation with a dead branch is taken
  as Continue (it may still be joined).
- **References** (`Ref`): `Input(k)`, `Constant(c)`, `Step { step, output }` (the step's k-th output in its kind's
  order, above), `State { entity, version }` with `version` `Initial` (the state current when the cycle started) or
  `Step { step, output }`. An effect step records the version it read, so replay is defined.
- **Effect state per derivation.** An effect reads the version its own derivation holds
  (`effects::apply_versions_counted`) and writes a new version superseding it. Two derivations that change one entity write
  sibling versions. **Unscoped** (`run_cycle`), they all stay in the graph, so that entity's global `current_node` is
  refused as branched (never resolved by a guess). **Scoped** (`run_cycle_scoped`), only the kept chains' versions
  are committed, so the entity has one current state again; a scoped cycle without an accept leaves the graph as it
  was. Each chain reports its steps' Event nodes (`Chain.events`).
- **State versions are not problem quantities.** A state version is a Quantity node with a `state_of` edge
  (`effects::is_state_node`). The whole-graph scans (`invoke::operands`, `invoke::state_features`,
  `CapabilityAddress::score_graph`) skip it: entity state is read through effects.
- **Scores.** Each kind's proposals are log-probabilities within the kind. The driver adds the caller's per-kind
  `kind_log_prior` (data: a class-A prior fitted from counts, or 0), drops proposals that repeat a step or exceed
  `max_branches`, and renormalises over the union. A derivation's score is the sum of its steps' combined scores plus
  its stopping terms. Both raw and combined scores are reported per step.
- **Atomicity.** Each application runs in its own region (`cfg.step.region`). A refusal (any `StepRefusal`, including
  one that ran out of its work allowance) discards the region: the graph is unchanged. Accept and Continue commit. If
  the graph's budget refuses that commit, the step is discarded and the cycle stops with status `Full`: an accept is
  never dropped silently.
- **Rejection.** Reject commits every node of the step's region (Results, an update's Event and state versions) marked
  `rejected` (attribute `REJECTED`) while `max_rejected_nodes` (counted in those nodes) allows; beyond it the region
  is discarded. Every rejection keeps a compact `Rejection` record (template, template id, step, kind, op, verdict,
  the step's raw and combined scores, the derivation's score, Results if stored) in `CycleOutcome.rejected`. A
  rejected node is never an operand: its derivation is not extended, and `invoke::operands` skips it. A rejected state
  version is never an entity's current state: `effects::current_node` ignores it (it is not part of the chain), so
  the entity's state is as before the step.
- **Continue at the last depth.** A step continued at depth `max_steps` can never be extended, so it is not accepted
  and not kept as a chain: it is stored exactly as a rejection (marked, within `max_rejected_nodes`), its record's
  verdict Continue. So the last depth cannot fill the graph with unextendable Results, nor leave its state versions
  current.
  - *Deviation from "oldest-pruned".* Working-graph nodes outside an open region cannot be released (regions are the
    only release mechanism, and a commit is final), so the bound keeps the OLDEST rejected Results and does not store
    later ones; their records are kept.
- **Templates and dedup.** A step's content id hashes (kind, op id, operands), an operand reading an earlier step
  replaced by that step's content id and the output index. A template id hashes the SORTED step content ids
  (`TEMPLATE_SEMANTICS`), so the same steps in another order are one template. Under `Dedup::Template` candidates are
  deduplicated by template id before the beam cut (`Search::PROPOSAL`); `Dedup::None` keeps them all. There is NO value-level dedup: equal values from different templates are evidence the
  scoring needs.
- **Determinism.** Candidates are ordered by score, ties by kind (Invoke, Effect, Dense), op id, operand refs, then
  frontier position and template id. Two runs on equal graphs give equal outcomes.
- **Budgets.** All explicit: `max_steps`, `beam` (under `Cut::Applied`, applications per depth, refusals not
  counted; under `Cut::Parents`, the parents extended), `max_branches`,
  `max_rejected_nodes`, `max_expansions` and `max_work` per kind, and per-kind step bounds (`InvokeBounds`,
  `EffectBounds`, `DenseBounds`; enumeration past a bound is refused with an error, never truncated). An expansion
  account is spent when the next application of that kind would pass it.
  - **What `max_work` charges** (`work_by_kind`): EVERY execution of the kind. (1) Proposing: the invoke kind executes
    each candidate binding (`Invocable::apply_within`) and the effect kind evaluates each role binding and number
    (`Effect::evaluate_on`) to test definedness; their program steps are charged. (2) Applying: the step's own
    execution (program steps; a dense map's multiply-adds), whether it is applied or refused (`StepRefusal.work`),
    and whether or not a later commit succeeds. A candidate applied after it was proposed is executed, and charged,
    twice.
  - **The bound limits the work done.** Each execution (proposing or applying) runs with
    `min(own bound, max_work[kind] − used)`: the capability's `work`, the effect's `EffectBounds.work`. When the
    account would pass, the execution stops at the bound, its work so far is charged, the step (or the depth's
    proposals) is discarded and the cycle stops with status `Spent`. So `work_by_kind[k] ≤ max_work[k]` always.
  - Cancellation (`AtomicBool`) is checked before every application: status `Cancelled`.
- **Status.** `Reached`: a derivation was accepted, and the depth it was found at was completed. The cycle stops after
  the FIRST depth with any Accept; later depths are not explored, so an accept is final for the cycle (an oracle used
  as an evaluation control must accept only at its target depth, or it stops shallower derivations from being
  extended). `Exhausted`, `Spent`, `Cancelled`, and `Full` (the graph refused to commit an accepted or continued
  step; chains already committed are reported). An error (a malformed argument or proposal, a bound refusal in
  enumeration, a goal test's error) returns `Err`; steps already applied stay committed (the scoped route discards
  its outer region).

## Goal tests and stopping

`GoalTest::test(g, t, goal, results, at) -> Decision { verdict, stop_log_prob }`. The graph is the task context, `goal`
the caller's goal node, `at` the derivation including the step.

- **Gold answers are never used at inference.** A test that compares values with a known answer (or functional
  equivalence with a held-out program) is an ORACLE: an evaluation control only, labelled so wherever it is used.
- `stop_log_prob` = log P(stop | state) enters the beam score: an accepted derivation adds it, a continued one adds
  log(1 − P(stop)). So stopping is ranked, not only declared.
- **`TypeGoal`** (declared node kind, optionally carrying an attribute or dense type) is the **minimal baseline**: a
  type match alone does not say a task is complete.
- **`ScoredGoal`** (P(stop) = σ(bias + w · f(state)) from caller-supplied features and weights) is the **intended
  route**. Its weights are class A (fitted from counts or by a convex fit, [learning.md](learning.md)).
  `ScoredGoal::new` refuses `accept_at` outside (0, 1] and a non-finite weight or bias, and the test checks them
  again; a feature vector of the wrong length, or a non-finite score, is an error (it stops the cycle).
- `GoalTest::test` returns `Result<Decision, String>`: an error stops the cycle with `Err`. In Python a goal test
  that raises stops the cycle, and the exception is re-raised as itself.

## Learning rules

Scorers (capability address, effect and dense-map scores, binding tables, kind priors, stopping weights) are data,
supplied by the caller. Learned ones must be class A: counted or convexly fitted, never trained through another
component. The cycle itself learns nothing.

## Promotion: from a template to a capability (R12)

The lifecycle is **acquire → compose → verify (functional) → promote → reuse**:
1. **Acquire.** Capabilities are acquired from examples (`qlm-synth`) or imported into the `Library`.
2. **Compose.** The cycle composes them: an accepted derivation's `Template` says which capabilities were applied
   to which inputs, constants and earlier Results. The template vocabulary (`Kind`, `Ref`, `TemplateStep`,
   `Template`, the step and template ids) is data in `qlm_program::template`, re-exported here.
3. **Verify (functional).** `qlm_synth::compose::from_template` compiles an invoke-only template into ONE program
   (a `Call` node per step, by content id; built by the term stage's lowering, `qlm_synth::term::lower`) and executes
   it through `qlm_program::exec` on the CALLER's cases: fresh, domain-correct inputs with the outputs of the
   caller's own reference. Every case must match. This is a **functional test**, recorded as such
   (`VerificationRecord`: kind "functional test (caller cases)", the number of cases, the caller's domain
   statement, the case-set hash). It is not formal verification: the engine has no formal or exhaustive mode, and
   a proof (research-layer Lean) would be another kind of record, never this one. The engine never makes cases
   from evaluation items.
4. **Promote.** The program is inserted into the `Library` under its content id, its dependencies the step
   capabilities (the library is validated: closed). Provenance: mode Acquired, composed from the step ids, the
   template id, the constants hash (a template id is relative to its constants: it hashes a constant by index), the
   verification record. An identical program is not duplicated. Any refusal (an Effect or Dense step, "not
   executable as a program yet"; a bad reference; an unknown id; an arity mismatch; a one-step wrapper that passes
   its inputs unchanged to its callee; a failing case) leaves the library unchanged. The provenance is persisted
   with the library (the `capabilities/1` section's optional `provenance`, [SECTIONS.md](../SECTIONS.md)).
5. **Reuse.** As an `Invocable`, the promoted capability is one invoke step of a later cycle: triangular, three steps
   when composed, is reached in one.

JSON: `run_request` with a `promote` field (`qlm_synth::compose::json`). Python:
`qlm.capabilities.promote_template(chain["template"], constants, library, cases, *, domain, work, store_bits,
result_bits, work_bits, max_steps)` takes exactly the template `run_cycle` returns.

## Not yet

- The composed session's stages (`compose::ComposedSession`) do not yet run under the cycle; qualifying the driver by
  parity against `ComposedSession` is next ([status.md](status.md)).
- Python: no cancellation handle; no per-operand binding features (`extra`).
- Rejected and last-depth evidence is released only by the scoped route; unscoped, it stays (bounded by
  `max_rejected_nodes`).
