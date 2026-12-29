# Deferred commitment at a distribution step

**Proposed DEL4 requirement for E3 review, 18 December.** An emitted id records an
observation. It does not establish which action explained it. Preserve every compatible
interpretation within the declared budget, with its own weight, dependencies and history.
Every omission must be measurable. This requirement extends [the joint choice](transition-choice.md).
It does not change v1 or the frozen delivery contract.

## Why carry alternatives forward?

The [Q-system reconstruction](https://chrishayuk.com/notebook/a-q-system-rule-never-replaced-anything)
keeps two attachments in one graph. The [prediction experiment](https://chrishayuk.com/notebook/can-a-language-from-1969-predict-the-next-token)
uses prefix reachability and continuation counts on a finite graph. That works under its
path measure. QLM cannot assume that another proof is another independent observation.
The [parity experiment](https://chrishayuk.com/notebook/a-q-system-can-hold-a-trillion-strings-but-never-sees-two-become-one)
shows why compact storage alone cannot bound repeated work. The [Absys reconstruction](https://chrishayuk.com/notebook/absys-did-not-unify-two-unknowns-it-waited)
keeps a dependency on both unknowns so binding either can resume the relation. Adopt that
dependency discipline without importing an equation solver.

## Audit before extension

| Question | Already expressible | Missing production semantics |
|---|---|---|
| Can alternatives coexist? | Typed nodes, provenance and weighted edges can represent mutually exclusive role bindings in one graph. | Declare choice scope. Prevent a path from joining incompatible branches. |
| Can work wait before a Goal? | An Event can reference operands and an operation by identity. No Goal is needed to store a reference. | The numeric offer gates discovery. Generalise the descriptor lifecycle, including pre-Goal mentions and unresolved roles. |
| Can later evidence matter? | Walk can follow a new edge to the relevant binding. LogScore can update the weights. | Dependency changes must cause bounded re-addressing once per revision, with invalidation and cancellation. |
| Can predictions combine? | Selection mixes equal id contributions. Reduction records ordered terms. | Outcome ids and scalars cannot recover the binding. Retain the action key before grouping. |
| Can observation leave uncertainty? | GraphWrite can attach weighted alternatives to successive Tokens. | commit marks a Result and ancestors, expire removes unchosen offers, and numeric_step/frame_state.rs said_result selects one by weight and id. None preserves an unresolved posterior across ordinary words. |
| Can equivalent states share work? | Distinct paths can point to one immutable node. | Walk combines by destination. It cannot certify proof equivalence or preserve multiple incoming witnesses on its own. |

The current search policy (cycle/search.rs and cycle/driver.rs) either keeps
the first candidate per template after ordering or applies every candidate. The first
policy can discard a witness. The second can repeat work. Neither policy constructs an
equivalence class with a reverse map to all compatible witnesses. Beam width limits
cost without bounding omitted probability.

The bounded region used for temporary computation cannot span a token append
(qlm-block/src/state/graph.rs). Promote only surviving descriptors and version references
through atomic settlement writes before releasing scratch state. Never keep a scratch
node id alive by accident. Do not mark a surviving possibility as a committed Result.

## Minimum semantics on the existing graph

1. Bind a choice to an epoch and observation boundary. Address a **witness node** for
   each distinct action before following edges to any shared value. Give each witness
   a model content id, ordered role and source versions, pending dependencies, compatible
   parent choices and expression cursor. Facts are unconditional. Hypotheses and their
   effects remain conditional. A historical link names a particular earlier version.
2. Use the existing scorer and selection once over eligible descriptors. For observed id
   t, update each compatible mass by its own likelihood, then normalise over the entire
   observed row. Gather equal t for prediction only. If all explanations have zero
   likelihood, refuse the update explicitly. Do not choose by node order. A completed
   word may still have several explanations. Record observation, new weights and a
   predecessor link atomically. Preserve the old version.
3. Continue the same cycle. A later read carries an assignment of choice ids to branches.
   Join only compatible assignments. Shared facts are readable in all branches.
   Conditional writes point to their parent witness. A branch cannot consume its rival's
   transfer debit. Only an explicit resolution with justification can promote branch-local
   effects to facts. A high posterior alone does not prove a relation.
4. For missing inputs keep the operation reference and edges to the unresolved roles.
   Wake through the normal address phase when a dependency version changes. A change
   on either endpoint suffices. Deduplicate by witness and dependency revision. No work
   runs for a still-missing input. Detect cycles by unchanged revisions and charge attempts
   to the same cycle budget. A deferred descriptor makes no assertion about its output.
5. Reuse a pure execution only for identical program content, ordered typed inputs,
   versions, relevant environment and execution semantics, including resource limits.
   Reuse the immutable output, never the caller's effects. Keep reverse dependencies.
   Merge entire future states only with a proof of identical future observations,
   transitions and effects under every legal continuation and edit. Otherwise retain
   separate witnesses. Equal surface, equal value and equal hash alone are insufficient.
   Indexes are rebuildable from graph and model data.

An exact duplicate of the same witness and evidence event has one vote. Independent
observations need distinct evidence ids. Distinct mutually exclusive explanations have
separate shares of a normalised choice. A shared ancestor's likelihood is applied once
per path, never multiplied again at a join. Reaching one state by several traversals
does not license summing them. Require a disjoint partition or deduplicate before scoring.

## Bounded uncertainty

Separate retained ambiguity from omitted mass. A 50/50 pair can be retained exactly with
zero approximation error. Charge discovery, pending witnesses, dependency edges, work,
live bytes, depth and age to caller-declared limits. Record retained, refused, deferred
and omitted mass separately with reasons. A work limit is not evidence against a branch.

For exact pre-execution weights, retain suspended descriptors and sum their mass.
For a bounded frontier use the total upper bound from the joint proposal. If prior
omitted mass is at most r and the retained conditional distribution gives observation
likelihood L, a worst-case posterior omitted share is r / (r + (1-r)L). This assumes
an omitted likelihood at most one and a nonzero denominator. For r = 0.01 and L = 0.001
it exceeds 0.90. Re-expand or explicitly lose the guarantee. Never carry a one-step
epsilon forward unchanged. When the retained row has zero likelihood, seek omitted
support before declaring the observation impossible. Do not promote a branch because
its competitors exceeded a budget. A bounded approximate emission needs an explicit
residual explanation, with no invented source binding.

## Discriminating engineering checks

The permanent test in crates/qlm-block/src/cycle/selection/deferred.rs supplies two
different directed roles and a common surface Token. It uses Walk, Selection, GraphWrite,
apply_writes and Reduction. A single emitted id leaves two equal weights on that Token.
A later cue points to evidence giving likelihoods 3/4 and 1/4. Reversing this edge
reverses the next-id probabilities. Changing only the losing branch's successor moves
its mass to a third id with the winner bit-identical. The old weights and both role
edges remain intact. Clones isolate the two counterfactual trials only. Both alternatives
within each trial use the same graph. The fixture explicitly schedules writes and uses
supplied likelihoods. It neither runs a learned session nor proves general branch isolation.

Before delivery, repeat through the composed session with intervening neutral words,
prefix replay, edit reversal, alias duplication, all-refused and capacity tests.

| Case | Discriminator |
|---|---|
| Counted gate and MEAN2 | Retain compatible operand descriptors on low-count prefixes. Measure availability, selected operation and causal intervention separately. Preserve the failed frozen gate. |
| Pronoun | Two antecedents yield the same pronoun. A later relation favours one. Swapping that relation reverses the next prediction with no entity renaming. |
| Ownership | Ambiguous donor yields two conditional histories. No mixed debit and credit from different branches. Reversing the source leaves the unchosen holding intact. |
| History | Retrieve, derive and recall the same number. A later question about its origin selects the appropriate version. Editing the current holding leaves the earlier one intact. |
| Suspension and reuse | Bind either previously missing role. Resume once per changed dependency. Duplicate aliases add zero probability and zero program executions. Distinct witnesses sharing pure work survive separate edits. |

These are requirements on addressing, weighted selection and graph settlement in the
existing driver. Execution remains bounded through qlm_program::exec. No private store,
solver, new learning rule or language-specific routing is proposed. E3 review must cover
branch compatibility, omission guarantees and promotion policy before fitting.

## Live session probe and the production boundary

`crates/qlm-block/tests/deferred_session.rs` registers a **test-only** operator via
StepOperator::Other on a synthetic model. It has fixed likelihood rows and no mutable
state. ComposedSession runs the ordinary distribution driver, push, settlement and
atomic graph writes. Two Token occurrences are the distinct witnesses. The fixture
seeds them at the second push. Each following Token has weighted edges to both sources
and an edge to the previous version. Walk starts at the latest Token. Selection projects
the addressed weights and supplied conditional distributions into one observable row.

Two common observations and END have equal likelihood under the two witnesses. Their
odds stay 99:1, including across the sentence boundary. The next observation has a
likelihood ratio of 9,801 in favour of the minority. Its posterior is now 99%, and the
next prediction reverses. Only the preceding posterior and the referenced source nodes
are read for that update. No prefix scan, replay or change of epoch drives the reversal.

A separate intervention uses TokenSet on the second source in the closed sentence.
This edit deliberately replays the committed log in a new epoch. Equalising the source
symbols equalises the likelihoods and restores the original 99:1 odds while preserving
both occurrences. The inverse edit uses the original epoch stamp and restores every
prediction bit. Replay checks compare graph and story stores after the live reversal,
the edit and its inverse. The probe tests the existing push path, with supplied emission
data and an explicit two-witness settlement policy. It neither acquires those likelihoods
nor changes retention for other reads. The 1% witness never leaves the graph.

### Minimum change to the unified lifecycle

| Event | Existing seam and required effect |
|---|---|
| Observe | A push durably records the id and origin. Associate it with the pre-observation action set and expression cursor. Do not mark any interpretation true. |
| Reweight | advance/settle produces a new immutable posterior version and predecessor edge for each compatible scope. Apply its writes atomically with observation. On refusal roll back both. |
| Commit | Invoke the existing Result commit operation only on explicit resolution, with a compatible dependency closure and a reason. Committing a word is insufficient. |
| Retire | Replace unconditional end-of-offer expiry for joint decisions with reachability from pending versions, durable facts and history. Release scratch promptly. Log contradictions, explicit withdrawals and resource truncation separately. |

No new session loop is needed for word-level retention. Move the fixture's scheduling
responsibility into the common proposal and settlement contract before adoption. Model data
must supply eligibility, conditional likelihoods and settlement references. A shared decision
must distinguish the consuming word boundary from intermediate spelling ids, cache the
actual proposal used for prediction, and preserve enough evidence to reproduce an unscored
push. A token edit invalidates descendants from the changed version, whereas a prospective
cue adds a new version. Rebuild from authoritative transitions on historical edits when
necessary. Test both paths independently.

For shared work, change the driver from discarding duplicate templates to grouping
eligible **pure** applications by a checked execution key after scoring. Charge discovery
per witness, execution per distinct key and fan-out per dependency edge. Keep one output
payload with separate result witnesses and parent assignments. Replay must recover these
links without a memo table. If a dependency changes, detach only the affected witnesses.
A mutable effect, branch-specific read or different execution budget requires a distinct
application unless equivalence is proved. The live fixture demonstrates persistent weights,
not this driver optimisation.

## Production status: D1 (owner ruling, 18 December: option B)

**Observations are authoritative.** The derivations that support an observation stay conditional graph state: each
is addressable on its own, and replay can reconstruct it. Since #216 the numeric read's offer asks for and commits
nothing. When the offer ends, the saying holds every Result that explains the said value (`expresses`), and the
rest expire. One predicate, `cycle::selection::is_held` (committed, or expressed by a Token), decides three things:
- what survives an offer (`lifetime::retiring`);
- what a mention may be re-pointed to (`graph_edit::repoint`);
- what a read reports (`ReadView::held`).

A Result is in one of four states, and the eventual model needs all four:

| State | Meaning | On the graph | Survives reconstruction as |
|---|---|---|---|
| Observed | something was said | a Token with `said/value` and its author | authoritative |
| Held | an interpretation still has support | a Result some Token `expresses` | derived: replay regenerates it |
| Committed | evidence establishes the conclusion | `status/committed` on the Result and its dependency closure | authoritative: a reconstruction that changes it is refused |
| Retired | the interpretation no longer warrants retention | `status/expired` (or `rejected` for a contradiction) | derived |

No production mechanism commits today. That is an intermediate state, not the design: commitment stays a required,
independent decision. Its refusal contract is kept by a direct regression test (`token_edit::
a_token_edit_that_would_change_a_committed_result_is_refused_with_nothing_changed`), and the same edit without the
commitment is accepted.

## Commit: the evidence requirements (proposed, for owner and guardian review)

A Result is committed only through `cycle::selection::commit`, and only when all of the following hold:
1. **A typed reason.** The decision names its reason from a closed set:
   - `Resolved`: the posterior of its choice scope, over the alternatives compatible with every observation so far,
     reaches a threshold;
   - `Sole`: after retirement it is the only compatible alternative, and the omitted mass is under a declared bound;
   - `Asserted`: a logged intervention or a verified capability states it.

   Observation alone is never a reason: committing a word is not enough.
2. **Model data, not code.** Thresholds and bounds come from the checkpoint with their provenance. There are no
   constants in the engine, and a checkpoint without them never commits.
3. **Logged and replayable.** The commit is a logged transition, so replay reproduces it. A commit that replay cannot
   reproduce is refused, which is the regression test above.
4. **The whole closure.** Everything the Result was derived from is committed with it (existing behaviour).
5. **Explicit withdrawal.** A committed Result is retired only by an explicit withdrawal with a reason (a
   contradiction, an intervention), never by expiry or by budget.

## D2: consuming the held alternatives

`frame_state::said_result` reduced a saying to one Result: the highest weight, then the lowest id. A later read
whose mention says 7 computed from 3 + 4 alone, and 4 + 3 had no dependants. `said_results` replaces it, and nothing
is chosen:
- **A mention is identified with every Result its saying holds.** One identity write (C3, `GraphWrite::Identity`,
  reason `Said`) sets its whole candidate set, with the saying's `expresses` weights kept unnormalised;
  `cycle::identity::resolve` is the one normaliser. With one held Result the mention is that Result, unchanged
  from T3 ("identity is the node"). With several, the identity is unresolved, and the mention node itself is the
  operand, standing for the set. This is ABSYS's discipline: an unresolved identity waits; it is not guessed.
- **The computation is shared.** Every witness carries the mention's value (a set whose witnesses differ in value is
  refused as malformed), so the later derivation runs once. Its Result is `derived_from` the mention, whose identity
  edges reach every witness: one payload, separate witnesses.
- **Re-pointing replaces the set.** A re-point replaces the whole set with the one held Result it names. The record's
  `from` is none for an unresolved set.
- **The views.** `MentionView::is` is the resolved identity (exactly one). `MentionView::identities` lists every
  witness with its weight. Python's `mentions()` has the same `is` and `identities` keys, and `reads()` has `held`.

**Tested:**
- a said 7 holding 3 + 4 and 4 + 3 is a mention with two equal-weight identities, in digit and in spelled form;
- a later read's derivations from it are `derived_from` the mention, never from one witness alone;
- both witnesses stay held;
- every other qlm-block test is unchanged, including the next-distribution and parity tests (the alternatives agree
  in value, so D2 is a mechanical-refactor change for prediction).

**Acceptance (guardian.md, D2 · reuse):** `tests/cases/d2_reuse.rs`, on ordinary input through the composed session.
"3 and 4 and 4" has two 4s, so the said 7 has two derivations with different parents, plus their reversed orders.
- **Reuse:** the said 7's mention is identified with all four witnesses. The weights are the saying's, kept
  unnormalised; the reason is `Said`; the shares sum to one. All four stay held, and none is committed.
- **One computation:** a later read's derivations that use the 7 are `derived_from` the mention, never from a
  single witness.
- **Independent invalidation:** an edit of the second 4 makes its two witnesses, and the later Results that used
  that 4 directly, history. The other witnesses, the 7 and the later Results that use it with another operand stay
  current. A further edit of the 3 leaves the 7 with no current witness, so the 7 and everything computed from it
  become history.
- **History stays:** historical witnesses stay held, and replay is equal.
- **Evaluated once (constitution rule 4):** the later read's 3 + 4 over the earlier question's mentions is each held
  witness itself. `cycle::invoke` addresses an equivalent retained Result through the graph's reverse
  `derived_from` index before executing: same provenance (the operation's content id), same ordered operands, same
  level, retained (held or committed) and eligible. The step is `Applied { reused: true }` and spends no work; the
  driver accepts a reused step only when it wrote nothing. A reused Result is held to the read's bounds on the value,
  as a fresh one is: the caller's result bound (`ResultBound`, a cut) and the ALU's result bits (`Bound`). It is
  not held to the execution's limits (steps, work bits), since nothing executes. **Semantic change, declared:**
  because a reused step spends no work, a read's derivation set can depend on what earlier reads left held whenever
  its work budget binds. The gate's budgets never bind, so the gate is unaffected. Ambiguity is decided on distinct
  Result nodes (a repeated operand, `x + x`, is one Result). Two distinct retained equivalents, or eligibility the
  graph cannot decide, are `RefusalReason::Undecided`: not an evaluation, but a cut (`CutBy::Undecided`), so
  the search is not complete. It is a cut under both `OnStateRefusal` policies, since it is not a malformed state
  write. **Temporary (DB-39, Q-systems, with D4's pending work):** rule 3 wants both equivalents kept as
  alternatives, not the step refused. Exit: an application with two retained equivalents, or undecidable
  eligibility, yields a pending record or both candidates, and no `Undecided` refusal remains. A read's own
  fresh candidates are never retained, so within one read nothing merges and the derivation set is unchanged.
  `read_log::view` bounds a read's Results by the Goal's record count (`QuantityTypes::records`), not by id order.
  Still re-derived: offers that expired unheld (each word start's read derives its frame afresh). Reusing them would
  revive expired Results, which needs a ruling on expiry, not a lookup.

**Not met (open, Q-systems):**
- **The reversal in production ("the initially weaker explanation wins and the subsequent prediction changes").**
  Still open. No production reader yet makes a prediction depend on which witness a mention resolves to, and no
  production writer constructs the holder relation it needs.
  It closes when S3 constructs `quantity.holder` from text and L1 (ROLE-ADDRESS-001) reads it, or through D3.
  Exit test: a relation edit reweights the 7's witnesses, the next distribution moves, and the inverse edit restores it.
- `graph_edit::derives_from` checks re-point cycles through `derived_from` only. The write plan refuses a cycle
  over `DEPENDENCY`, so this check is now redundant, and it should be deleted in favour of that refusal.

**Infrastructure acceptance with supplied state** (owner ruling, 19 December). This is not the production reversal
above.
- `d2_reuse::supplied_holder_evidence_reverses_the_weaker_witness_of_a_said_value_and_nothing_else_moves`.
- **Fixture:** "3 and 4 and 4 and 4", with a said 7. Its six witnesses (3 + each 4, in both orders) are held with
  equal weight. Holders are supplied through C1 with provenance `Supplied`, in S3's relation (`quantity.holder`
  from mention to the holder's Token, whose identity names the Entity): Tom holds the 3, Lily the first two 4s,
  Sam the third.
- **The weaker reading** is Tom's 3 with Sam's 4, a third of the prior.
- **Evidence** "Tom and Sam have 7" (holder edges on the 7) reverses it to ≥ 0.99 under a fixture
  `ReweightPolicy { floor: 1e-3 }`.
- **Controls:**
  - "Tom and Lily" keeps the stronger reading;
  - evidence consistent with every witness moves nothing;
  - value-only evidence moves nothing;
  - a floor of zero keeps inconsistent witnesses in place at share zero;
  - evidence no witness meets is `Unsupported`, typed.
- **Nothing commits or retires.** The posterior is derived, deterministic and stored nowhere.
- **The rule** is `cycle::identity::posterior`: the evidence weight times `max(likelihood, floor)`, normalised by the
  one normaliser. D3 uses the same rule with the role read's offers as the likelihood. Here the likelihood is
  `quantity::holders::likelihood`: 1 if the witness's operand holders are among the total's holders, else 0.
- **Not covered:** replay of the supplied state (temporary exception DB-38, register on #218; owner S3). It is
  applied outside the session's log, so a replay does not rebuild it. Exit: holder writes go through the session
  log, and replay of a session with holders is equal, tested with at least two holders and a namesake. The posterior is a function of the graph, and it is recomputed on whatever graph holds the evidence.

D3 (learned reweighting, where the alternatives differ) is measured against B2Y on quality, not parity.

## D4 review increment • resuming a directed binding

For a slot transition still ambiguous at the sentence boundary, a pending
mention identifies a missing input. It cannot say which writes can run. The
transition now records each outstanding directed write as an Event on the
same graph. The Event names the holder and target mentions, the observation
Token, the slot class and the original tick. The pending edge on each
unresolved mention still names the Sentence. Only the final write per
holder and class in that transition can take effect.

A logged MentionRepoint visits incident operations through the reverse
index. Each checks both of its own inputs. Immediate and resumed writes
read previously examined mentions through `slots::referents::recorded`.
An ambiguous set waits. Each singleton must resolve through
`identity::reference::target` to a current, eligible Entity. An ineligible
endpoint refuses the operation even if its label and the number of
candidates are unchanged. The effect pins the specific
identity revisions through derived_from. The identity.use links identify
the owners of those pins without importing predictions that happened to
use the same Token. A missing pin or superseded revision excludes the use.
The history API can still inspect the old version. Current walks check the
head before following it.

An unfinished operation, or one still responsible for the head, has demand.
An independent successor ends demand at that holder. A repeated notification
of an unchanged revision causes no further effect. For a live write a fresh
identity revision, including an assignment to the same target, requires a
fresh check and replacement when ready.

A correction to a different holder is evaluated at the destination using
the original observation tick. If the old effect still owns its head, a
surviving witness takes over or the head is withdrawn. If a later version
already superseded that effect, leave the successor and its history intact.
A same-holder restatement or target-only edit cannot reactivate the
superseded write. A covered peer may restate its original identity
even after the writer moves. Inspect the writer's effect at the original
holder in the same observation, class and tick. A superseded historical
effect can establish that demand ended there. It cannot license a new
write. Retirement and rejection still exclude an effect.
The request may return to its own withdrawal at the original tick.
A newer independent destination refuses the whole correction, including
when its value equals the historical one. A correction cannot restate
another operation's withdrawal.

The regression `historical_redirect_uses_the_destination_at_the_original_tick`
checks the same redirect before and after a later observation. At c4636e39
a late redirect of the original writer silently omitted the destination
write, although replay was exact. Inspect both slots and each effect's
ordered uses. On conflict require unchanged graph, mutation revision,
accounting and log.

Inspect each Event through `slots::deferred::binding`. The `checks` list
records triggering revisions. The `effects` and `withdrawals` lists name
the versions written, in order within each list. The latest effect can
itself be historical. The `self_bindings` list names the Entity each time both
mentions meant the same one, which binds nothing. Check eligibility before use. For this transition
each readiness check and each version write costs one application and one
work unit. Admission uses the session's physical allowances and the graph's
node, edge and retention bounds. Failed edits do not commit work or advance
the session log. There is no independent queue or polling at prediction.

Run the open checks with

```sh
cargo test -p qlm-block --test compose_sections slot_identity_sets
cargo test -p qlm-block --lib slots::deferred::tests
```

On 38134d9b, giving one Entity a dependency on an earlier, superseded
revision caused the immediate write to refuse while the deferred operation
succeeded. The graph-level test `stale_endpoint_is_refused_before_either_binding_write`
now requires both to refuse for each role, with no new readiness record,
effect or graph revision. It constructs the stale dependency explicitly.
It measures neither the frequency of those inputs nor a learned handoff.

Report distributions, directed versions and checks separately. This scope
covers deferred slot requests and logged identity edits. It excludes
cascading wakes (DB-23), arbitrary graph mutations and general learned
dependency discovery. Engine owns this restriction until a chained binding
can resume under a declared shared budget without another input Token.

Admission includes ended requests. The reverse index first yields incident
role edges without allocating a list. A fan-out above the edge allowance,
node-read limit or scratch limit refuses before collecting any IDs.
Reserve the bounded ID buffer, then count directed fields by borrowed
iteration and reserve the history before testing liveness. Both roles can
reach one operation. They occupy two entries before deduplication and cause
at most one execution. An ended request contributes physical inspection
cost and zero logical checks or applications. The follow-up test exercises
17 ended records and a refusal one value below the 88-value bound.

### Admission during a deferred binding

The same eligibility walk handles an ordinary reference and a binding
that resumes during a logged edit. During resume, reserve the endpoint
and every traversed dependency link against the edit's remaining read
allowance. A second use still requires inspecting the link. Only the
first visit expands a node in that walk. Revision checks include the
history of the owner. The peak bound includes the live request list,
the current operation's fields, the walk's visited nodes and space for
the identity history, seen set and current subset. The walk borrows
edges in their original order. It can cancel before an endpoint,
dependency or history entry. Ordinary committed and historical semantics
remain unchanged.

At zero remaining reads an attempted resume now refuses during dependency
admission, before effect planning. Keep a one-short effect control in
addition to this earlier refusal. The tests also check exact charging
for a repeated source, two uses of the same history, scratch exhaustion
and cancellation. This scope does not establish admission for unbounded
chains, arbitrary raw graph edits or every ordinary read.

### DB-23 exit test for independent design review

This is an open requirement. At 38134d9b the logged mention edit takes
one incidence snapshot and is the only production caller of
`slots::deferred::resume`. Binding writes create slot versions. The
waiting roles expect identity revisions. No existing effect of that
writer can supply the missing identity of another operation. Two writes
unblocked by the same edit test fan-out only.

Use ordinary recorded operations and a frozen graph. Before the edit,
requests A and B must both be live. A lacks one input. B lacks a
specific directed dependency that only A's effect can supply. Record
their role order, scope, producer, revision, endpoints and witnesses.
Give an independent peer C its own dependency. Neither the initiating
edit nor a shared lookup may furnish B's missing input.

1. Resolve A's input once. Without another token, query, prediction or
   edit, observe A's eligible effect, then B's check against that exact
   effect and B's eligible output. Each executes once. A duplicate
   notification on unchanged revisions produces no additional effect.
2. Fork the ordinary log before the trigger. In the control prefix use
   one legal earlier relationship intervention to withhold only A's
   support for B. Verify the altered edge and B's missing dependency
   before applying the identical initiating edit once to each fork.
   No mutation within the wake, extra triggering edit, polling, manual
   binding or special replay is allowed. Without a legal pre-trigger
   intervention the gate stays unmeasured. B must remain pending even
   with an equal-valued rival. C's eligibility,
   directed history and output remain identical. Restore the edge on a
   fresh replay and recover the positive trace. Verify the intervention
   actually took effect. A refusal cannot be scored as a pending B.
3. Repeat with a superseded A, a same-value new revision, a changed
   endpoint and a request whose demand ended. Historical pins remain
   inspectable. A live replacement cannot read a stale effect. A committed
   dependency change refuses atomically. No ended request executes.
4. Compare exact admission with one unit short on each controlling
   physical limit. Cancel before and between checks and writes. Refusal
   preserves graph and mutation revision, pending set, history, work and
   log. Retry from that state must match uninterrupted execution. A cycle
   with no available first effect cannot invent one or poll indefinitely.
5. Reconstruct from ordinary transitions alone in two fresh processes,
   including a cut while both requests wait. Compare the ordered checks,
   execution counts, logical pins, effects, costs and remaining demand.
   Compare prediction bits separately. Equal distributions alone cannot
   satisfy the test.

Engine requests independent review of the missing dependency semantics
before implementing them. This contract authorises no new scheduler,
state store, evidence policy, training or release. DB-23 stays open.

## Supplied holder reconstruction (DB-38)

The Rust intervention `GraphEditRequest::Holders` replaces the ordered joint
holder edges of one quantity mention. Each `HolderRef::Existing` names a
Token with Entity candidates. `Fresh` requires an explicit word and an
unexamined Token. This asserts a distinct supplied Entity even for a
namesake. It refuses an active slot model, which owns its own formation and
pending bindings. No resolution is inferred from other occurrences.
The record keeps the old edges, requested roles and assertion mode. An empty
list removes the links and leaves the Entities and previous records intact.

The test of the weaker witness now uses the same logged edit and checks
reconstruction at every replacement. The namesake control checks exact
cold replay, ordered logical identities and weights after an unrelated
word edit, and refusal of a word edit that would silently retarget a
supplied assertion. Node numbers can shift across an edited reconstruction.
Supplied evidence remains an intervention. There is no production role
acquisition, new prediction policy or Python constructor in this change.
