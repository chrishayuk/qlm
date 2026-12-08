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
  | Effect | `EffectTransform`: `effects::apply_versions` | the effect's content id | an update: the new state nodes in role order, `Keep` roles omitted (the Event node is written, not an output); a query: its Result |
  | Dense | `DenseTransform`: a `DenseMap` (`linalg::Matrix`) from one dense type to another | the map's content id | one NEW Result node carrying `x · M` (never in place; `derived_from` the operand; provenance Statistical) |

- **`run_cycle(g, t, goal, inputs, constants, transforms, test, cfg, cancel)`**: the driver owns the beam, budgets,
  regions, templates, goal tests, deduplication and determinism. At most one transform per kind.
- `invoke_step` remains as a thin wrapper over the same enumeration (`invoke::enumerate`), so its callers, tests and
  Python are unchanged.
- **The invoke address** is the caller's explicit choice: its own `Scorer` (a score function or vector), or the
  graph-addressed one, `capability_address::CapabilityAddress::cycle_scorer` (for `invoke_step`, `score_graph`): a
  fitted counted table that reads the Capability nodes' candidates, the graph and the derivation
  ([capabilities.md](capabilities.md)). Python: `run_cycle(..., invoke={..., "address": CapabilityAddress})`.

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
  (`effects::apply_versions`) and writes a new version superseding it. Two derivations that change one entity write
  sibling versions; until the caller keeps one derivation, that entity's global `current_node` is refused as branched
  (never resolved by a guess).
- **Scores.** Each kind's proposals are log-probabilities within the kind. The driver adds the caller's per-kind
  `kind_log_prior` (data: a class-A prior fitted from counts, or 0), drops proposals that repeat a step or exceed
  `max_branches`, and renormalises over the union. A derivation's score is the sum of its steps' combined scores plus
  its stopping terms. Both raw and combined scores are reported per step.
- **Atomicity.** Each application runs in its own region (`cfg.step.region`). A refusal (any `StepRefusal`, or a step
  past its kind's work bound) discards the region: the graph is unchanged. Accept and Continue commit.
- **Rejection.** Reject commits the Results marked `rejected` (attribute `REJECTED`) while `max_rejected_nodes` allows;
  beyond it the region is discarded. Every rejection keeps a compact `Rejection` record (template id, step, kind, op,
  verdict, score, Results if stored) in `CycleOutcome.rejected`. A rejected Result is never an operand: its derivation
  is not extended, and `invoke::operands` skips it.
  - *Deviation from "oldest-pruned".* Working-graph nodes outside an open region cannot be released (regions are the
    only release mechanism, and a commit is final), so the bound keeps the OLDEST rejected Results and does not store
    later ones; their records are kept.
- **Templates and dedup.** A step's content id hashes (kind, op id, operands), an operand reading an earlier step
  replaced by that step's content id and the output index. A template id hashes the SORTED step content ids
  (`TEMPLATE_SEMANTICS`), so the same steps in another order are one template. Candidates are deduplicated by template
  id before the beam cut. There is NO value-level dedup: equal values from different templates are evidence the
  scoring needs.
- **Determinism.** Candidates are ordered by score, ties by kind (Invoke, Effect, Dense), op id, operand refs, then
  frontier position and template id. Two runs on equal graphs give equal outcomes.
- **Budgets.** All explicit: `max_steps`, `beam` (applications per depth; refusals do not count), `max_branches`,
  `max_rejected_nodes`, `max_expansions` and `max_work` per kind, and per-kind step bounds (`InvokeBounds`,
  `EffectBounds`, `DenseBounds`; enumeration past a bound is refused with an error, never truncated). An expansion
  account is spent when the next application of that kind would pass it; a work account when a step would pass it (the
  step is discarded). Either stops the cycle with status `Spent`. Cancellation (`AtomicBool`) is checked before every
  application: status `Cancelled`.
- **Status.** `Reached` (the depth where a derivation was accepted is completed), `Exhausted`, `Spent`, `Cancelled`.
  An error (a malformed argument or proposal, a bound refusal in enumeration) returns `Err`; steps already applied stay
  committed.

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
