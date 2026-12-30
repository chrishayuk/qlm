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

## Major integration review

**If the graph disappeared, which parts of this model would still work?**

Repeat all five reviews on the combined tree at each major integration milestone, including
a stack entering main, a new native checkpoint composition and a model proposed for promotion.
Review the interactions even when every component has approval. Record the base and integrated
SHAs, checkpoint digest or fixture, policy sources, reviewer and reproducible commands.
The independent guardian gives a verdict for each review. Delivery records empirical acceptance
separately. Revisit affected findings whenever the integrated path changes.

| Review | Evidence required on the integrated path |
|---|---|
| Architecture | Trace ordinary input through acquisition, reload, prediction, edit and replay. Identify which graph nodes and directed edges choose candidates, which decisions consume them and which caches can be rebuilt. Identify any result still computable from words, positions or a private store alone. |
| Information loss | At each reduction, name the distinctions the next operation requires. Follow equal labels, repeated values, competing witnesses and corrections through projection. Invalidate one dependency and verify the other remains usable. Record the first irreversible loss, owner and exit test in the register. |
| Causal behaviour | Predict the direction of the change before testing. Hold words, parameters and budgets fixed. Redirect a relevant edge, remove its support, add an irrelevant edge, undo and replay. Check unaffected distributions bit for bit. Permute node identifiers consistently and compare witnesses under a one-to-one mapping, including multiplicity, weights, revisions, pins and provenance. |
| Hidden computational dependencies | Trace every active parameter and implicit input to its last consumer, including defaults, identity, termination, retention and deferred work. Independently reproduce the [dependency checks](#hidden-computational-dependencies) before crediting a retirement. |
| Resource correctness | Compare attempts, admissions and refusals against the base at identical limits. Verify physical traversal, peak scratch and retained state, including cache misses, cancellation and replay. Require the [resource controls](#resource-correctness) for changed paths. |

For every active read, report the number of eligible examples, successful constructions,
directional changes, invariant controls, refusals and incomplete runs. Separate supplied
fixtures from acquired policies and ordinary held-out language. Distinguish a prediction
that survives edge removal from a typed refusal or a read that never ran. Check whether a
sequence-only control reproduces the intact computation. A crash on deleting graph storage
does not demonstrate dependence on a relationship.

Attach the five verdicts and evidence to the integration record. Mark missing evidence
untested and keep the corresponding claim open. Classify differences as consistent
renumbering, a declared semantic effect or unexplained. Any unexplained difference blocks
acceptance. Technical CI and component approvals cannot substitute for these verdicts.

For consolidation reviews, use the [completion register](completion.md). Report
which execution routes disappeared, which semantic distinctions remain and
which violations are open. For a claim of general addressing, require the
[negative control and its positive counterpart](completion.md#addressing-expressiveness).

### Resource correctness

An unchanged answer on successful executions can hide a loss of admission.
Run the same populations at their original caller limits. Report the first
divergent step, charged reads and peak scratch separately from elapsed time
and resident bytes. Independently account for preparation, lookup, failure
and invalidation. Check cold and warm runs, shared targets, repeated uses,
permutations, irrelevant edits and restoration. Test exact and one-short
bounds and cancellation at each phase. A failed attempt must leave history,
published state and the next retry intact. An ample run checks arithmetic
only. Raising a limit or dropping a charge cannot clear a regression.

For slot traversal run all four [admission panels](../../crates/qlm-block/tests/cases/admission_matrix.rs)
with `cargo test --release --locked -p qlm-block --test compose_sections admission_matrix`.
Require 296 prefix admissions and 512 ordered layouts at the smallest tested
limit, plus both larger controls. Also require 2,720 exact and one-spare
token cases and 1,152 mixed shapes. A missing or ignored panel fails Rust CI.
For changes to placed or retained rows, run the [copy and spelling
fixture](https://github.com/chrishayuk/qlm/blob/0979580a/tests/release/README.md#copy-with-spelling) against the archived
digest as well as testing conflicting declarations. A refusal to load a
previously supported declaration is a regression even if arrays match.

### Hidden computational dependencies

For each changed mechanism record the source, version, units, defaults, binding
point and readers. Include derived constants, address order, numerical reduction
order, dimensions, budgets, cached state and compatibility inputs. Follow acquisition,
save, reload and replay as well as the live read. List dependencies that bypass a
declaration or survive a switch to another source. Use the
[working inventory](hidden-dependencies.md) to find affected consumers.

1. Predict an observable effect and an irrelevant control before the run. Hold the
   executable and other inputs fixed. Remove, perturb and substitute one input at a
   time. Distinguish structural removal, zeroing and unsupported declarations.
2. Compare intermediate addresses, witnesses and weights, full distributions, work
   and stop reason. Push the answer and continue through END. Where work can wait,
   inspect missing requirements, wake, cancellation, refusal, expiry and retry.
3. Restore each input and cold replay bit for bit. Give coverage, refusals and
   untested branches. An unchanged winner or a quiet fixture cannot justify deletion.
4. Name the shared consumer of each surviving effect. Demonstrate equivalence at
   that boundary and through later reads. Link deleted code, callers, migration and
   independent parity evidence. Keep an inventory entry open while a dependency
   can still execute independently. Block unexplained effects and silent fallback.

### Execution compatibility and migration

Apply these checks when changing checkpoint admission, graph execution,
capture reuse, or the numerical backend. Record which cases the engine
supports. Experimental comparators provide stress cases only.

* Separate what the graph can store from what an importer can validate
  and what the runtime can execute. Test shape, encoding, byte length,
  aggregate storage and peak working memory independently. Exercise the
  exact and one-over boundary for each limit. A wider row fitting a total
  storage budget does not establish execution support.
* Identify the required execution contract and its version at the format
  boundary. Remove a required field, add an unsupported one, and reseal
  an otherwise valid fixture. Require explicit refusal before publishing
  an executable checkpoint. Test a complete round trip with an independent
  reader. A checksum alone cannot detect a dropped declaration after resealing.
* Specify visibility per read, including whether the current item counts
  towards the window, which edges cross a boundary and which rows are
  padding. Place a sentinel at each side of the cutoff. Check the first
  excluded row, the final included row, ties and empty support. Reject
  unsupported visibility instead of silently widening it.
* Record source tensor identity and layout, derived constants, arithmetic,
  packing, reduction order, fusion and row grouping where they influence
  execution. Vary batch size, final-row demand and the alignment of the
  resumed suffix. Compare each output coordinate and each historical use
  with fresh uncached execution. Include unchanged replay, a no-op
  substitution, relevant and irrelevant edits, pairs of edits and
  restorations. Record the input layout, first differing operation, row
  and intermediate value even if the final choice agrees.
* A cache hit needs the same logical inputs and a compatible execution
  contract. Identify the graph, committed revision and dependencies of
  each owner. Vary one dependency at a time and verify exact reuse or a
  miss followed by correct recomputation. Charge validation, invalidation,
  reconstruction and any temporary copies. Measure peak storage for live
  retained and temporary values together. Keep distinct occurrences
  independently editable after sharing.

### Measuring relationship dependence

Delivery freezes a held-out population before evaluation. Pin its digest, document
boundaries, prefix and target positions, eligibility rules, edit plans, controls and
permutation seeds. Reuse this population across milestones. Report any change as a
new series, with an overlapping baseline where possible. No evaluation example enters
training. At each prefix take the intact prediction before observing the target. Start
each intervention from the same state with the same model, words, rows and budgets.

| Paired run | Intervention and required control |
|---|---|
| Relationships removed | Retain nodes, words, numerical rows, `sequence.precedes` and `sequence.in_sentence`. Remove all other edges. Invalidate affected caches and recompute reads. Distinguish direct read dependence with rows held fixed from effects already encoded in those rows. Flag information leakage or an unsupported state. |
| IDs permuted | Consistently relabel **all** node references, including rows, indexes, witnesses, dependency and revision pins. Check the inverse mapping. Every probability, support and outcome must agree bit for bit under relabelling. Report each permutation separately. |
| Matched edit | Change one predeclared relationship, with an expected target and direction. Run a matched irrelevant edit, undo and replay. Require the directional effect, unchanged unrelated outputs and exact controls. |

For every read and the final distribution report the following on the same successfully
paired positions, with the target word denoted by `y`.

- **Bits lost** are `log2 p_intact(y) − log2 p_intervened(y)` per position. Report the
  signed sum and mean, plus uncertainty over paired documents. Positive loss on removal
  means the intact relationships helped. Report negative effects too. Zero probabilities
  require explicit infinite or undefined results, without adding a measurement floor.
- **Share changed** is the number of full probability vectors with any bit difference
  divided by the number of paired positions. Report numerator and denominator, plus
  scheduled, eligible, active, unsupported, refused, omitted and exhausted counts.
  An empty denominator is unmeasured. A read that produces no comparable distribution
  gets a coverage entry and its observable evidence, never an invented probability.
- Report both end-to-end and per-read results. Per-read effects overlap and cannot be
  summed to estimate the final effect. Report directional wins and control failures.
  An improvement claim requires positive held-out utility, matched effects and clean
  invariance checks. A larger response to ablation alone earns no credit.

Record architectural and performance verdicts separately. For graph-native model
acceptance use a freshly acquired checkpoint that constructs relationships from text,
retains distinct competing occurrences, learns which paths to read, revises predictions
after edits, and generalises to unfamiliar words and situations. Report quality and cost
against frozen B2Y separately. Beating B2Y is not a prerequisite for the architectural
verdict. Until the harness runs, expected ablation outcomes remain hypotheses.

## Computational authority

For every research qualification and integration PR, answer the six public API questions
at the end of the [template](../../.github/pull_request_template.md). Include the consumer
dependency manifest, the public commands or calls used, and a trace from each learned
decision to its native producer and checkpoint state. Follow [the authority rule](principles.md#public-api-and-computational-authority).
Guardian independently verifies the exact revision and withholds QLM-native qualification
for a violation or missing evidence. CI can check coverage. It cannot establish ownership.

Record **interface integrity** and **computational authority** separately as demonstrated,
failed or unverified, with supporting evidence for each. Either failure or missing evidence
prevents native qualification. These checks do not replace the owner decision process.

### Interface integrity

Run `python3 scripts/architecture/public_api.py /path/to/consumer/Cargo.toml` on each
external Rust package or workspace with its reviewed lockfile and cached dependencies.
It checks the frozen Cargo resolution across features and targets, following intermediary
packages. Only the reviewed checkout's `crates/qlm-api` ends a traversal. Check the same
package again if reachable outside that boundary. For other facade sources, require
source verification before extending this check. CI scans tracked manifests outside the
root and direct engine crates. Review all other consumers, build configuration, optional
paths absent from the resolution, dynamic loading and non-Rust code separately.

### Computational authority evidence

Trace the value delivered to the caller after the last application transformation. Capture
the actual final result before comparing it with stock execution. An application returning
a learned blend of public outputs fails even if all its dependencies pass. Inspect the
fit path separately for externally supplied weights or policies. Replaying intermediate
API responses alone cannot qualify the application.

For successful distribution requests use the following cold comparison. The final JSONL
contains one complete delivered response per request, without the startup header. Use
the independently recorded stock revision and native checkpoint ID.

```sh
python3 scripts/architecture/check_replay.py "$CLI" "$MODEL" requests.jsonl final.jsonl \
  --revision "$REV" --checkpoint "$ID" --timeout 60
```

The runner starts in a fresh directory with a copied executable and checkpoint. This is
process isolation, not a filesystem sandbox. Verify component provenance independently.
For a negative control perturb a nonwinning probability or a dependency witness while
holding the predicted ID fixed. The comparison must fail. Keep refusal tests separate.

1. Train from observations through a public surface. Record revisions, budgets, inputs,
   checkpoint identity, predictions, full distributions and dependency witnesses. Separate
   fitted parameters and acquired computations from researcher-supplied choices.
2. Save a native checkpoint. Start the standard runtime in a clean environment with only
   the checkpoint and new requests. Exclude the application, corpus, auxiliary state and
   derived caches. Compare predictions, distributions and dependencies exactly. If only
   post-save results are observable, explicitly leave pre-save parity unverified.
3. Hold inputs and parameters fixed. Remove or redirect a responsible relationship,
   test an unrelated edit and compare against the predicted changes. Exercise any warm
   caches and prepared plans against cold execution after editing. Check restoration and
   deterministic replay exactly. Every accelerator must rebuild from authoritative state.
4. Attach commands, receipts, failed controls and unresolved API requirements. Identify
   predictions that survive removal. An external comparison or a partial check must keep
   its narrower label. Requalify after every change to computational authority.

### Minimum occurrence control

Run `python3 -B scripts/architecture/occurrence_control.py target/release/qlm`.
The release CI subset uses seed 703 and three answer frequencies. It requires familiar-cue
calibration, intact reload parity, causal removals, unrelated controls and exact undo with
history. Preserve the renamed-cue preference for unequal targets. Report calibration
and joint mass independently. Keep the known miss visible without requiring its persistence. Full qualification retains the nine fits and
stale, redirection and generalisation controls. This control only covers post-save
occurrence behaviour.

For the [v0.7 milestone and fixtures](engine-requirements.md), first qualify two
independently acquired programs in isolation.
Supply both to QLM through a supported interface. Change only the relative evidence
and demonstrate fitted probabilities change in the complete saved model. Require full
pre-save and cold parity, separate interventions on each relationship, restoration,
replay, unseen identities and warm-plan invalidation. A pair of rules within a single
occurrence policy cannot satisfy this milestone.

## Production PR checklist

Keep all thirteen headings in the [PR template](../../.github/pull_request_template.md).
The [constitution workflow](../../.github/workflows/constitution.yml) checks for answers.
Documentation and test changes may use “n/a”. For production changes, explain any
inapplicable item. Link the relevant code and executable checks.

For graph infrastructure changes, apply the proposed [Knotrail review rule](knotrail.md). Identify the structural authority, justify each retained local implementation and show that Knotrail remains independent of QLM semantics. Record the mechanism removed separately from any policy retirement.

For production changes require independent review of the exact head across the engine,
pretraining and mid-training. Trace every checkpoint input to a Rust producer or declared
external data. References are verification only. Require the Rust CLI reproduction without
Python, graph evidence before observation, a replay control and the [debt delta](python-debt.md).
Include the [hidden dependency review](#hidden-computational-dependencies) and [resource controls](#resource-correctness) for every changed path.
For execution, storage and migration changes include the [compatibility checks](#execution-compatibility-and-migration).
A passing component test alone cannot qualify an end-to-end workflow.

1. **What did we unify?** Identify the shared state, addressing, execution or settlement
   contract and the production callers that now use it.
2. **What did we remove?** Name the old mechanism and any remaining callers, flags and
   deletion conditions.
3. **Which principle does this advance?** Identify the constitutional rule, DEL4 condition
   and decisions affected.
4. **Where is semantic identity preserved?** Identify the occurrence, directed path, scope,
   revision and dependencies that remain addressable after prediction. Which caches can be rebuilt?
5. **Relationship-only intervention.** What changes when just one edge changes? Which
   unrelated bindings stay fixed, and what happens on reversal?
6. **Missing, ambiguous or exhausted.** What stays unresolved, how can work resume and
   which dependencies must survive? Give the bounds, retirement reasons and atomic refusal
   when no candidate can safely retire.
7. **Behaviour against the base.** Separate the equivalent refactor from intentional semantic
   changes. Give the relevant parity, quality and cost evidence.

For each temporary exception, record the affected rule, reason, scope, owner, tracking link
and a testable removal condition in the register. A recorded gap remains open. A permanent
change to a principle requires an explicit dated owner decision.

## Evidence integrity

Apply [the invariant](principles.md#evidence-integrity) at the decision and at the next
consumer. For each reproduced defect, require a permanent regression and a control that
preserves legitimate behaviour. Check typed outcomes and graph effects alongside predictions.

| Case | Required distinction | Control |
|---|---|---|
| Evidence and output eligibility | Change a witness that cannot receive mass. Check effects on other outcomes, including the split at fixed total mass. | Hold the graph fixed and change only the output mask. Disable the relevant weight, restore the link and compare the full row after reconstruction. |
| Required provenance missing at the root or in a dependency | Report unsupported evidence. A valid sibling cannot supply the missing proof. | An absent optional observation leaves existing weights unchanged. |
| Repeated operand or reference | Count one computation once. Preserve ordered operand positions. | Distinct witnesses for equal values remain independently editable. |
| Search cut by a budget, pruning, cancellation or a refused resource write | Record incomplete search and its cause, or return a typed refusal. | A fully evaluated and rejected alternative need not make search incomplete. |
| Unresolved mention | Keep its candidates or pending binding and scope. | Binding the missing input enables the affected read without borrowing another mention's identity. |
| Retired relationship | Distinguish retirement from absence. Preserve the reason and revision within declared bounds. | A live transitive dependency protects its source version. |
| Zero total support | Report unsupported evidence. Never invent uniform mass. | Normalise positive support without reviving zero-weight alternatives. |
| One survivor | Keep it unresolved if the search lost alternatives. | One logically eligible witness in a complete scope may justify commitment under the declared policy. |

For commitment, inspect the recorded reason, scope, dependency versions, eligibility,
remaining uncertainty and any search cuts. Replay the decision and verify that an edit
invalidates only the affected witnesses. A score of one after pruning cannot clear this check.
Report supplied fixtures and ordinary production input separately.

## QLM-ARCH · executable constitution

Run `python3 scripts/architecture/invariants.py` and
`cargo test --locked -p qlm-block --test architecture_structure` from the repository root.
After fetching the locked build dependencies, set `CARGO_NET_OFFLINE=true` for offline builds.
The fixtures use local data. The runner requires each named Rust test to run and pass.
It reports elapsed fixture time separately from compilation.

| ID | What a pass establishes | What it leaves open |
|---|---|---|
| ARCH-01 | A supplied transfer changes its debit on a source-edge swap, preserves the recipient and total, and reverses exactly. Composed slot and numeric edits also change actual reads. | The fixture supplies transfer roles and binds cycle inputs. Learning those roles from text is separate. |
| ARCH-02 | Namesakes have separate paths. An edited destination can change while projected slot weights stay fixed. | Production construction of namesakes |
| ARCH-03 | A rare explanation wins later in a live session with a supplied operator. A composed numeric read reuses multiple witnesses. | Learned reversal through ordinary reads |
| ARCH-04 | One cycle execution with repeated operands supports two supplied Goals. Either can close first. | Discovering equivalence automatically across applications ([#225](https://github.com/chrishayuk/qlm/pull/225#issuecomment-7865932785)) |
| ARCH-05 | Composed edits retain the original operands and exclude stale Results from current use. | All nonnumeric readers |
| ARCH-06 | Capacity, missing support and pending identity have distinct outcomes. Refused write lists preserve state. | Missing nested holder provenance ([#223](https://github.com/chrishayuk/qlm/pull/223#issuecomment-7865956030)) |
| ARCH-07 | A beam cut leaves a sole eligible survivor uncommitted. Work and graph exhaustion are visible. | Recording every cut, including refused step writes, and testing the eventual commitment policy ([#231](https://github.com/chrishayuk/qlm/pull/231#issuecomment-7865953670)) |
| ARCH-08 | A supplied program absent from the counted table resolves by content, receives a score and executes in the cycle. A separate checkpoint fixture exercises composed acquisition. | Autonomous selection among competing new capabilities |
| ARCH-09 | Synthetic Rust fit kernels, graph readout loss versus live base predictions, exact evidence and format-3 round trip | Production fit driver parity, learned relationships and a complete CLI workflow |

Keep the failing cases linked above as merge blockers on the PRs introducing those contracts.
Add each regression and its control to the suite when its API lands. Never mark a missing API
as a passing production test. Keep quality, generalisation and efficiency in delivery qualification.

### Structural ratchet

The [Rust visitor](../../crates/qlm-block/tests/architecture_structure.rs) parses production
source under qlm-block, qlm-cli and qlm-python. It checks selected direct mutations,
execution and selection entry points, loader defaults, compatibility names and the visibility
of writable graph handles. The [inventory](../../scripts/architecture/sites.txt) records each
matched site at the initial baseline `1c9bbe76` by rule, path, function, primitive, syntax hash
and occurrence number. These are review sites, including legitimate boundaries. A match alone
does not establish a defect. The [debt register](status.md) records the semantic assessment.

Remove the exact corresponding lines when deleting sites. The Rust check reports both new
and stale entries. The base revision's [review check](../../scripts/architecture/review.py)
rejects added allowances, including restored ones. Do not regenerate the inventory to make
a change pass. A necessary change to a shared contract needs an independently reviewed
change to the rule. Keep replacements and deletions together.

The visitor cannot infer receiver types, expand arbitrary macros, or recognise every newly
named algorithm. Review helpers, policy data, aliases, module boundaries, new crates and
deletion claims independently. Green checks alone cannot close a DEL4 condition.

### Python and Rust boundaries

The [Python check](../../scripts/architecture/python_boundary.py) compares changes in every Python file
against the PR base, including renamed drivers and imported helpers. Explicit verification
paths cover fixture generators, Python tests and named native references. Checkpoint writers
remain subject to the scan. Check each retired ID against its own recorded source deletions.
Branches based on ad60c254 lack this workflow. Run the scan and guardian review manually on
pretraining and mid-training until the workflow is present there. Check the [open responsibilities](python-debt.md)
when reviewing a deletion. Explicitly inspect imported helpers, callbacks and renamed entry
points. The check detects known syntax and cannot determine whether arbitrary code participates
in training. Check the standalone Rust build with `sh scripts/architecture/rust-only.sh`.
The container sets `QLM_REQUIRE_NO_PYTHON=1` to reject an interpreter on PATH.

### Protecting the checks

The [workflow](../../.github/workflows/architecture.yml) compares the proposed merge against
the PR base. Changes to core crate sources, Python bindings, research and CLI scripts,
the Python register, constitution, checker, architecture workflow, manifest or named tests require one
decision at the current head. Keep the guardian's architectural assessment separate from
the GitHub account recording the decision. Inspect the diff and explain coverage changes
first. Resolve blocking findings before approval.

* For a personal repository owner's own PR, the owner can post a standalone PR comment
  `QLM-ARCH APPROVE <full-head-sha>` and rerun guardian-review. Use `QLM-ARCH BLOCK <full-head-sha>`
  to withdraw it and rerun. The last matching comment in creation order controls. A new
  commit requires a new decision. This records owner authorization, without claiming
  independent GitHub identity. No additional account or formal review is required.
* A non-author owner, member or collaborator can still approve the current revision with
  `QLM-ARCH` on its own line in a formal review. This remains the route for outside authors
  and organizations. An explicit owner block above takes precedence.

Only the human owner types either decision. No agent may post one, including an
implementer, guardian or coordinator. Report any decision you did not see the owner write.
An approval is valid only after a guardian assessment comment on the same head. Delivery
verifies the order, revision and resolution of findings before merge. The owner records
authorization. Independent guardian review remains mandatory. Edited decision comments
are ignored. Post a new comment to reverse a decision.

**Residual risk (DB-32).** The repository owner owns this risk. The shared token cannot
distinguish the human from agents or prove independent review. Delivery checks the record
manually. Exit when a distinct guardian identity (the option explored in #248) posts the
assessment and CI requires that identity's assessment on the current revision before
accepting the owner's decision. A missing or stale assessment must then fail.

The workflow uses the base checker. A policy amendment cannot authorize itself.
Repository administrators control required checks and workflow protection separately.

## Acceptance evidence

The [Rust CI workflow](../../.github/workflows/rust.yml) runs the workspace tests. The examples
below are existing regressions. Their scope matters.

| Check | What it establishes | What still needs separate evidence |
|---|---|---|
| [Composed slot move and inverse](../../crates/qlm-block/tests/cases/slot_edit.rs) | Moving a relationship changes a composed prediction and reversal restores it | Construction of the intended relationship from language |
| [Identity](../../crates/qlm-block/src/slots/versions/tests/bindings.rs) and [versions](../../crates/qlm-block/src/slots/versions/tests/chain.rs) | Supplied namesakes and as-of bindings can be distinguished | Autonomous resolution, including genuinely ambiguous input |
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

B2Y is a benchmark, not a parity target. Its source is the tag `archive/model/del3-b2y`
(`fcfcf2c`); its checkpoint, binary, evaluation settings and results are stored outside the
engine. Run the comparator from that archive. `main` need not load its checkpoint format.
Classify each claim before evaluating it. Exact parity applies against the PR base revision.

| Change | Evidence required |
|---|---|
| Equivalent refactor | Bit-identical behaviour in the promised domain, including unaffected controls and rollback |
| Semantic replacement | Declared differences, causal tests, held-out gains and regressions, and measured cost against B2Y |
| Mixed change | Separate the refactor, semantic change and any refit with controlled comparisons |

For every change, including a semantic replacement, declare the affected scope before testing.
Compare all unaffected behaviour bit for bit with the PR base revision. Cover other reads,
unaffected positions and sessions without the trigger. An irrelevant-edge intervention alone
does not cover these controls. Investigate collateral changes before acceptance.

DEL4 may refit affected parameters, change checkpoint formats and delete obsolete paths.
Refuse incompatible inputs explicitly. Historical execution lives at the archive tags, not on `main`.

For each semantic replacement identify the new information, the directed relationship that
controls the read, the deleted mechanism and the predicted effect. Hold words and parameters
fixed within DEL4. Reverse or repoint the relevant edge and check the predicted direction.
Add an irrelevant edge as a negative control. Check the evidence as well as the distribution.
State the resource envelope and distinguish refusal from invariance.

Report supplied fixtures, production execution and learned behaviour separately. Model acceptance
requires ordinary input on independently held-out examples. Report quality, generalisation,
latency and peak memory against frozen B2Y, including regressions. Mark missing measurements
as outstanding. A passing synthetic intervention alone cannot qualify a fitted model.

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
