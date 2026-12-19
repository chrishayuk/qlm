# Architecture review

Read the [constitution](../../AGENTS.md#architectural-constitution) at session start and after
context compaction. Use [principles](principles.md) for the full constraints and the
[register](status.md#lost-identity-register) for known losses.

**The central question is what a later computation can still do.** Suppose a stored fact and
two different calculations all predict “five”. The model can combine their support when it
predicts the word. If a later correction invalidates one operand, only the dependent calculation
should lose support. Can the next read still find the other two explanations, without reconstructing
them from text? A trace of a discarded explanation cannot answer that question.

## Who decides

- The **engine owner** implements the change, migrates callers and removes superseded paths.
- The **architecture guardian** independently inspects the source and tests at the proposed
  revision. Request changes and block architectural approval for a regression even when CI
  passes or quality improves. Cite the rule, source location, failing case and evidence needed
  to clear the finding. Anyone who implemented the change needs a different reviewer.
- **Delivery** assesses held-out quality, cost, reproducibility and release readiness. A
  performance gain cannot waive an architectural finding. A causal graph effect alone
  cannot establish a quality gain.

These are review responsibilities. GitHub branch protection and reviewer permissions are
separate repository settings.

## Production PR checklist

Keep the eight headings in the [PR template](../../.github/pull_request_template.md).
The [constitution workflow](../../.github/workflows/constitution.yml) checks for answers.
Documentation and test changes may use “n/a”. For production changes, explain any
inapplicable item. Link the relevant code and executable checks.

1. **What did we unify?** Identify the shared state, addressing, execution or settlement
   contract and the production callers that now use it.
2. **What did we remove?** Name the old mechanism and any remaining callers, flags and
   deletion conditions.
3. **What architectural debt did we eliminate?** Name the
   [debt-burndown register](status.md#debt-burndown-register) entries closed. A PR that adds an entry is refused
   unless the owner records an exception.
4. **Which principle does this advance?** Identify the constitutional rule, DEL4 condition
   and decisions affected.
5. **Where is semantic identity preserved?** Identify the occurrence, directed path, scope,
   revision and dependencies that remain addressable after prediction. Which caches can be rebuilt?
6. **Relationship-only intervention.** What changes when just one edge changes? Which
   unrelated bindings stay fixed, and what happens on reversal?
7. **Missing, ambiguous or exhausted.** What stays unresolved, how can work resume and
   which dependencies must survive? Give the bounds, retirement reasons and atomic refusal
   when no candidate can safely retire.
8. **Behaviour against B2Y.** Separate the equivalent refactor from intentional semantic
   changes. Give the relevant parity, quality and cost evidence.

**Block** (owner, 19 December 2026), even when CI and benchmarks pass, any PR that introduces:
- compatibility code that exists only to load or reproduce historical checkpoints;
- a duplicate computational mechanism;
- a hidden semantic fallback or an invented default;
- an unjustified feature flag;
- premature commitment or irreversible identity loss;
- a new abstraction without a stated architectural purpose.

For each temporary exception, record the affected rule, reason, scope, owner, tracking link
and a testable removal condition in the register. A recorded gap remains open. A permanent
change to a principle requires an explicit dated owner decision.

## Acceptance evidence

The [Rust CI workflow](../../.github/workflows/rust.yml) runs the workspace tests. The examples
below are existing regressions. Their scope matters.

| Check | What it establishes | What still needs separate evidence |
|---|---|---|
| [Composed slot move and inverse](../../crates/qlm-block/tests/cases/slot_edit.rs) | Moving a relationship changes a composed prediction and reversal restores it | Construction of the intended relationship from language |
| [Identity](../../crates/qlm-block/tests/slot_identity.rs) and [versions](../../crates/qlm-block/tests/slot_versions.rs) | Supplied namesakes and as-of bindings can be distinguished | Autonomous resolution, including genuinely ambiguous input |
| [Deferred session](../../crates/qlm-block/tests/deferred_session.rs) | A rare alternative survives live pushes, edits and replay under a supplied operator | Retention and reweighting by ordinary production reads |
| [Graph writes](../../crates/qlm-block/tests/graph_writes.rs) | Refused write lists preserve state | Every production mutation follows the transactional path |

For a new production claim, run ordinary input through the shipped path. Hold tokens, values,
parameters and budgets fixed. Change one directed relation, inspect the selected occurrence
and downstream effects, then apply the inverse. Include a sham edit and an unrelated branch.
A word-order swap tests construction separately. A correct answer through a stale dependency
fails the test. For equivalent computations, check both work sharing and independent invalidation.

Test ambiguity over time. Let two explanations emit one token, then supply later evidence that
reverses their ranking. Close shared uses in both orders. Verify that a transitive dependency
survives until its last live use ends. For Extend and Retain, hold immediate support fixed and
exercise all four combinations in [principles §2](principles.md#2-graph-native-requirements-2026-12-08).
Mark supplied graph facts, supplied policies and learned behaviour separately.

CI runs the tests that exist. It cannot decide whether a new claim has adequate coverage.
The guardian checks which tests ran, which production callers they exercised and what remains
unproven. Record the verdict against both [scorecards](status.md#two-del4-scorecards).

## Deferred commitment across steps

Keep LH-7 open until a later computation can use the alternatives. Evaluate each milestone
separately on the production path.

- **D1 · observation.** A saying can hold several weighted Results without committing them.
  When the offer closes, keep all live dependencies, including those of shared intermediates.
- **D2 · reuse.** Let two distinct derivations produce seven. Consume that seven in a later
  computation. Verify both original parent identities and dependencies without re-executing
  either derivation. Change one relationship so the initially weaker explanation wins and
  the subsequent prediction changes. Reverse it and check unrelated branches and total mass.
- **D3 · learned reversal.** Repeat the reversal with acquired parameters after neutral words
  and a sentence boundary. Require ordinary input, a trace and held-out quality evidence.
  A fixture that supplies the likelihoods establishes a control only.

## B2Y and DEL4

**No backwards compatibility requirement** (owner, 19 December 2026). History lives in git, release tags,
archived checkpoints and frozen reference packages, not in the current engine. Keep B2Y runnable with its own
frozen engine, checkpoint, evaluation settings and recorded results, and compare DEL4 against it natively. The
current engine must refuse an incompatible checkpoint at load, with a typed error naming what is missing, before any
session is built; it never invents a parameter or keeps a legacy path. This is required behaviour, not a claim that
every loader already complies: a loader that still defaults is inherited debt in the register. Archived engine
history (git, frozen packages) is separate from historical facts in the working graph (versioned relations and the
precise versions a computation used). A one-time offline migration is allowed where justified. DEL4 checkpoints
declare their resource and retention policies explicitly. Classify the change before evaluating it.

| Change | Evidence required |
|---|---|
| Equivalent refactor | Bit-identical behaviour in the promised domain, including unaffected controls and rollback |
| Semantic replacement | Declared differences, causal tests, held-out gains and regressions, and measured cost against B2Y |
| Mixed change | Separate the refactor, semantic change and any refit with controlled comparisons |

DEL4 refits affected parameters, changes checkpoint formats and deletes obsolete paths. Existing capabilities
are re-established through the target architecture, not carried over. Correctness, architectural integrity and
simplification take precedence over short-term benchmark preservation.
Require deterministic replay within each pinned revision. Investigate unexplained differences.
Record the commit and hashes of the checkpoint, engine binary, configuration and population.
Report coverage, refusals and resource use alongside scores.

## Background for reviewers

The [Q-system reconstruction](https://chrishayuk.com/notebook/a-q-system-rule-never-replaced-anything)
motivates coexisting interpretations. The [next-token experiment](https://chrishayuk.com/notebook/can-a-language-from-1969-predict-the-next-token)
asks how to predict before resolving them. The [duplicate-work experiment](https://chrishayuk.com/notebook/a-q-system-can-hold-a-trillion-strings-but-never-sees-two-become-one)
explains why storage sharing alone is insufficient. [Absys](https://chrishayuk.com/notebook/absys-did-not-unify-two-unknowns-it-waited)
motivates suspended relationships. Compare the [deferred-commitment experiments](deferred-commitment.md),
[joint decision proposal](transition-choice.md) and [graph-native audit](graph-native-audit.md)
with the production source before accepting a claim.
