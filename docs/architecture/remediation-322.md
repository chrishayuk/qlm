# Engine inventory for the remediation review

This is the implementer's ledger for [Guardian's assessment of tree
1db62eb1](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7960854355).
The numbers identify the entries in its B1–B5 order. They count overlapping
behaviours, so adding the five totals would double count work. The review
baseline is 14 decisions, 8 mixtures, 5 copy mechanisms, 6 fitting paths and
10 transitional paths. The [independent recount](#independent-recount-at-the-334-review) records the later reviewed totals. The [earlier recount](recount-322.md) distinguishes
policies from loop sites.

The [completion register](completion.md) maps all 37 active IDs to Guardian’s
classification and tracks independent execution boundaries separately.

The [Knotrail consolidation review](knotrail.md) links structural mechanisms to these obligations. It carries no retirement credit on its own.

The [hidden dependency audit](hidden-dependencies.md) follows the 39 entries
remaining after #340. It records observations separately from retirement credit.

Engine owns the changes below. Delivery owns the verification record.
A proposed deletion needs both absence of the old entry point and positive
evidence on the replacement. Sharing a reduction does not remove the policy
that supplies its inputs. A preserved numerical difference requires a named
test. Unproved parity blocks retirement.

## Reproduction and scope

Use 42a37bc8 as the main baseline. The review branch descends through
29cf333c (#324). Compare each child with its parent.

| Revision | Implementation removed | Replacement and observations |
|---|---|---|
| 1519ce0c | Separate immediate and resumed effect writes in the #330 preview, label-dependent explicit bind, materialisation and attribute counters in #331 | One binding request per occurrence and class, one effect writer, directed dependencies on existing identity revisions. Check `slot_identity_sets`, `graph_edit`, `reference_` and `each_consumer_role`. Preserve old history and refuse edits of protected dependencies. |
| 66aeba50 | Private best and ranking rules, four normalisers, accumulation of duplicate endpoint evidence | Shared rank and ordered reduction. Compare ties, nonfinite inputs, qualified edges, diamonds and rejected conflicting weights. |
| 25d062d5 | Independent fixed and gated member partition and scatter, partial publication on failed traces | `Selection::redistribute` and all-or-nothing path traces. Keep the outside odds and protected outcomes. |
| 436885f8 | Independent value-table line searches and iteration drivers | Native descent owns acceptance, history, limits and stopping. Compare all 35 records of `bench/compose/value_parity.rs`, including failures and work. The earlier isolated comparison matched 164,777 bytes. |
| 70d659f8 from 8758345c | `fit/selected.rs::likelihood`, inline word likelihood and its duplicate report in `fit/clauses/loss.rs` | `fit::native::credit::Conditional` scores one set of frozen offers. Test both offset conventions against previous expressions, including local credit, before frozen verification. |

The first four rows form #334. Its first commit carries the member work
from #326 (2362ab05) and reductions from #327 (e4a1ddd5). It replaces
#330 (be239ec4) with corrections from 4eccf927 and 856d5679, and #331
(1be27eb7) with the revision-based implementation from 272bd004.
Those PRs remain on hold. The comparison tree 89e65f85 has no place in
the ancestry. The constitution, release oracles and research from other
teams are separate review dependencies.

### Common source above #334

| Source | On this branch | Deletion and check |
|---|---|---|
| ce46b31e and 9ba959dc | Same commits | The mutex and private span index are gone. Read the active gap's graph links, including zero lengths. Check single gaps and every prefix with `occurrence_space.rs`. |
| 33b2a63a | 0594667a | Story class and fixed or gated partition loops use the same ordered reduction. Check extreme logits and exact rows. |
| 8758345c | 70d659f8 | Shared native likelihood as above. |
| 756a26aa | 92f43bde | No Python decision callback or injected scorer. Require templates from the checkpoint. See the [migration tests](python-debt.md) and the two current file hashes updated in the drift ledger. |
| c9545417 | Guarded wake change | Cumulative work is admitted before binding effects. Exercise cancellation after one effect, ended requests, exact limits and retry with unchanged graph, work and log after refusal. |

To check the common parent 38134d9b, extract 436885f8 into an empty directory. Apply each
binary diff against 436885f8 in table order, using 9ba959dc for the first
row. Compare paths, executable bits and contents with 38134d9b. Only
this ledger should differ. Keep the source IDs separate from
observations on individual branches.

### Further corrections on the same lineage

At 4f0656e3 one resolver checks both immediate and resumed binding
endpoints. The graph-level stale dependency test failed on 38134d9b for
the delayed writer. See the [DB-23 test](deferred-commitment.md#db-23-exit-test-for-independent-design-review)
for the remaining causal requirement. The next change deletes the
separate reverse-edge hash map and keeps ordered source lists on the
destination nodes. Its [measurement](recount-322.md#reverse-links-and-region-compaction)
includes region compaction, memory and single-gap and all-prefix costs.
These changes do not retire any additional strict policy.

### DB-23 scan accounting

At 0d242d5a the resumed endpoint check uses the shared eligibility walk.
The follow-up replaces two filtered incidence passes with one ordered
scan and decodes each request in one pass per inspection. The edit must
revalidate it after changing the mention. A missed edge consumes a read.
Only a retained role or field adds to the request storage bound. Check
`misses_cost_reads_at_the_visited_endpoint_only` for the zero-match,
last-match and off-destination cases. In the 17-ended-request control
the bound rises from 88 to 126 reads, still 88 held values. No operation
executes. Interrupting the two-request edit at each of 125 polls checks
the prior costs, revision, requests, log length and reconstruction.

These are local bounds on request discovery, version checks and effect
reservation. The eligibility walk's internal filters, ordinary slot reads
and chained wake semantics still require separate verification. There
is no change to the document allowance or ranking.

### Metering the eligibility walk

The next correction removes the separate dependency-history estimate.
Selection, membership and identity checks now charge where they visit
the graph. A miss carries no witness or candidate. A consumer's source
links test membership in its revision set without rescanning the whole
history per link. The binding resolver examines the current set and
resolves a singleton against the same immutable graph borrow. It no
longer reconstructs the same history for each step in that check.

At `adab8b4d`, in the 17-ended-request case, checking the two distinct effects once
per immutable inspection bounds the work at 121 reads and 92 temporary
values. The status map ends before the edit. Each request, directed use
and check is preserved. Duplicate notification still inspects the trigger
and request, and produces no additional application or effect.

The two-revision dependency test now charges 146 resumed reads. It checks
all shorter budgets including the original 64 against the unchanged
mutation revision. The exact session test replays each of 255 cancellation
cuts. These changes leave production limits unchanged. A tight budget
can therefore refuse an edit that previously escaped accounting. DB-23
still needs ordinary slot read admission, the remaining write planning
and protection scans, and the causal chain test. No inventory reduction
is claimed for these corrections.

### DB-23 prior effects and same-tick replacement

The previous inspection called `is_version` inside the charged walk,
but that call allocated all matching holder links without charging the
scan. A resumed replacement collected them again. Public version tests
and binding inspection now use one constant-space singleton check. The
check charges every inspected arc in readiness and resume. A missing
holder or a second link, even to the same Entity, refuses the request.
The current edit retains the validated holder only within its immutable
inspection. Resume validates again after mutation.

The duplicate notification still executes zero operations. It now pays
seven more reads for the prior effect in this fixture. The 17-ended
fixture adds 22 holder visits and two saved holder IDs, giving 143 reads
and 94 temporary values. Its previous 121/92 limit must refuse without
debit or mutation. The two-revision control still admits at exactly
151 reads including discovery and 11 temporary values. Production
allowances are unchanged.

Return to a previous holder used to look up the slot edge a second time.
The shared version planner compares its checked head with the actual
effect or withdrawal IDs of the request before accepting an equal tick.
An explicit edit names the head found at its clock. A new observation
names no prior version. The historical value, tick or holder alone cannot
authorise a restatement. Tests cover reversal, a replaced head, legal
return, extra arcs, cancellation and refused malformed holders. Ordinary
slot metering, the remaining version-chain and protection scans and the
causal wake gate stay open.

### Slot evidence before reduction

Previously settlement called `SlotView::assignment_offers` for ranking,
cloned all offers, then called `SlotView::pins` to validate heads and
walk again for every supporting assignment. The second walk, the full
offer clone, the filtered support vector and the second value lookup
on stale heads are gone. The same `Walk::scores_with` visit supplies
both scores and the version pins for the emitted word. A direct or
two-hop witness contributes its actual version IDs before the destination
maximum. A repeated version is pinned once within an assignment. Separate
assignments still write their own directed support and probabilities.

The walk tests require the exact contributing edges for both Max and
Sum, including distinct equal edges and excluded intermediate nodes.
Observer refusal returns neither a partial ranking nor partial support.
The slot projection test requires five distinct versions behind a single
winning node and excludes an unrelated namesake. Prediction requests
no pins. The slot write list still places marginal edges before support
nodes and is discarded on refusal. The ordered score and evidence
policies remain counted. In particular, two eligible destinations with
the same word in one assignment share that assignment’s union of pins.
Their value edges are distinct. See LI-12 for the selective revision
and sibling checks required before claiming independent use.
This removes a repeated traversal within
settlement only. Admission for ordinary nested dependency visits and
the cost of the exclusion filter still require review.

### Slot version inspection after the 98d50b76 review pin

Engine removed the collecting relation lookups for functional slot fields.
The ordinary held-value check reads holder and value in one pass, with
fixed scratch per field. It still refuses repeated destinations, even equal
ones. Deferred admission requests just the holder through the same scan.
The regression `reading_a_slot_version_checks_both_roles_in_one_scan`
checks every interruption point, unrelated links here and elsewhere,
missing values and duplicates.

In the eight-token ambiguous-holder test, 94 checks of two versions
visit 658 outgoing links per phase for these two fields together. The old
two scans account for 1,316 inspections. Eligibility still costs 18,612
visitor debits per phase in the instrumented one-pass build. These counts
cover neither the entire operator nor its peak storage. The declaration
of 13 counts tokens and entities, a different unit. Ordinary admission,
direct settlement and cancellation remain open. No policy count changes.

### Ordinary slot preflight and repeated assignments

Engine removed the call to `nodes_of(Entity)` in `SlotStep::physical`.
The same declaration runs before admission and in the operator. It now
reads two lengths without enumerating nodes or allocating an ID list.
The graph replaces its redundant typed-node count with the entity count.
Tokens cannot be added in a region, so typed usage is total length
minus token count at the root, or length minus region start inside it.
Only discarded entities decrement the count. The region regression
checks clone, nested commit, rejected writes, retained references, discard
and 4,096 unrelated nodes at fixed token and entity counts.

A single immutable read checks each distinct version once. The scratch
map holds at most one optional destination per visited version. The
exclusion set holds stale versions only. Neither escapes the call.
Starts and exclusions still select the paths separately for each
assignment. The projection regression checks the ordered per-assignment
pins on overlapping walks, a broken dependency and restoration.

In two instrumented runs of the 19 slot identity tests, the ordered
first visits agreed for every successful call. The samples include
repeated reconstruction and cancellation tests.

| Phase | Calls with version checks | Checks before | Checks after |
|---|---:|---:|---:|
| Apply | 3,696 | 14,946 | 7,390 |
| Settle | 3,672 | 14,884 | 7,344 |

In the eight-token case each phase went from 94 checks to two.
Field inspections fell from 658 to 14 and eligibility debits from
18,612 to 396. Those diagnostics cover just version checks. They do
not bound the walk, temporary values or total time. Ordinary admission
still needs to account for nested visits and simultaneous scratch,
including the map. Check settlement directly without a preceding
prediction and exercise atomic refusal, cancellation and retry before
closing it. LI-12 and the policy counts are unchanged.

### Distribution settlement admission

The previous graph-only path could complete a push under an allowance
which refused reading the same position. The regression
`direct_settlement_checks_the_same_allowance_even_without_prediction`
accepted that push before the correction. It now requires refusal before
mutation with zero, one and two predictions, then checks retry, row and
replay equality. Keeping the prefix and lowering the allowance matters.
Replaying that prefix under a reduced limit cannot substitute for the
preflight.

The distribution chain and the settling operators both reserve their
physical declarations with `StepCosts::admit`. The limits apply to each
operator. A group must fit before graph preparation. A nonwriter does
no settlement work. Only a successful push posts settlement charges.
The test with two writers and a nonwriter checks one-short traversal
and scratch limits at the last writer, unchanged prior costs and exact
admission with 1,000 earlier reads. A separate row-only refusal test
caught rollback retaining a failed request's charges. Rollback now
restores all four counters from before the request.

Physical accounting changes intentionally. Each committed distribution
settlement adds its operator's declared reads and updates the held peak.
It contributes no extra prediction applications or prediction work.
Compare both counters explicitly when replaying old traces. This covers
the distribution steps in `steps::settle`. It does not measure the
separate open-word spelling transition. Nested eligibility debits, path
scratch, preparation allocations, cancellation within an ordinary walk
and tighter limits for a previously admitted row-backed prefix remain
open. No allowance coefficient or policy count changed.

### Reusing an identity check within one dependency walk

On the child of 59e594ba a full dependency must pass `check_use`
before recursion. Its destination has already had its history checked
on that immutable graph. Remove the repeated history validation when
entering that node's candidate set and use the owner from the same
revision scan. A root or a candidate reached through an alternative
still requires its own validation. Nothing survives into the next walk.
See `validating_the_incoming_use_never_licenses_a_sibling_or_an_any_candidate`
for independent owners, broken pins and revisions on a shared endpoint.

The deferred two-revision test now requires 123 reads and 10 held
values, down from 151 and 11. Readiness accounts for five reads.
The test checks exact admission, all 118 smaller resume allowances and
a one-short held limit. Two applications and two work units remain.
A local comparison against 59e594ba matched all 14,336 eligibility
outcomes, including typed errors, for two owner encodings with shared
or distinct targets and damaged histories.

For a separate estimate of ordinary costs, instrument the 19 common
`slot_identity_sets` tests, including replay, and group successful calls
with at least one version inspection. Compare the ordered version IDs
and field visits against the 9d59c523 slot projection. Both matched.
Count each field arc and each charged eligibility visit once.

| Phase | Calls | Eligibility visits before and after | Largest combined subtotal before and after |
|---|---:|---:|---:|
| Prediction | 3,696 | 1,422,920 → 1,168,244 | 850 → 650 |
| Settlement | 3,672 | 1,406,684 → 1,155,796 | 718 → 554 |

These calls include repeated prefixes. If every visit also counted as
one declared node read, eight prediction calls in
`live_requests_replace_only_uses_of_the_revised_mention` would still
exceed 602 including 18 declared reads. No settlement in this sample
would exceed it. This comparison does not establish a total work bound
or an equivalence between those units. Ordinary nested admission remains
open. No limits or strict counts changed.

### Dependency priority and remaining walk costs

At 6cad47e4 the dependency loop counted a suffix starting at the
first possible later dependency. After a short circuit it kept the
uninspected suffix too. The filter could still evaluate the skipped
prefix. All figures from that revision below count callbacks. The
separate predicate measurements follow the table. Relation priority
and insertion order still determine the first error. Run
`irrelevant_prefix_is_charged_once_and_priority_still_beats_insertion_order`
with all three types present. A root with 17 unrelated edges consumes
18 visits. The same 14,336 eligibility outcomes matched the parent.

The two-revision control now needs 118 reads including readiness and
10 held values. All 113 shorter resume limits refuse. Both uses of a
shared leaf still count. The 31-read resume checks every smaller limit.
The wake test interrupts all 247 remaining polls, eight fewer than on
the parent, with unchanged revision, evidence, log and costs on refusal.

For a paired comparison run `compose_sections slot_identity_sets` on
both revisions, excluding `direct_settlement` and `cancellation_at_every`.
The latter replays once per poll, so it no longer has equal multiplicity.
Measure only successful calls. On 18 tests the ordered version IDs and
field counts match, including repeats. Eligibility debits drop from
241,316 to 203,730 over 744 prediction calls with checks, and from
228,868 to 192,724 over 720 settlements with checks.

Also count outbound slice lengths on entry to the numbered-edge filter
in `check_heads` and each `select` in `Walk::follow`. Include calls
without version checks. These extra observations reproduce the earlier
ordered visits. The following sums test a proposed accounting convention
where each arc visit consumes one traversal unit in addition to declared
reads. They are partial diagnostics, **not** a new allowance or charged
session totals.

| Successful calls | Count | Peak including declaration and version checks | Also including head discovery | Also including walk filters | Above 602 after both |
|---|---:|---:|---:|---:|---:|
| Apply | 1,330 | 598 | 600 | 1,147 | 12 |
| Settle | 1,304 | 518 | 528 | 1,147 | 8 |

In the eight-token case 36 assignments still scan the same two version
nodes 47 times each in the walk. Both phases have 13 declared reads,
14 field inspections, 274 eligibility debits, 94 head discovery visits,
94 source and 658 through-edge inspections. The 658 come from two
seven-edge versions. Sharing head validation did not eliminate these
walks. Any replacement must preserve every directed hop and assignment,
even for equal values. Check per-use exclusions, malformed versions,
ties, ordered support and LI-12 independently. Full nested admission
and accounting of simultaneous scratch remain open.

### Physical filter correction after 6cad47e4

Relationship Research found that `enumerate().skip(start)` after
`relation_visits` can evaluate the predicate on the skipped prefix.
Engine reproduced this in an instrumented development build. With 17
unrelated edges followed by one full dependency the filter ran 36 times
for 19 charged edge visits. The two other debits cover the root and
descent. Stopping after 19 debits also evaluated all 36 edges.

The graph now takes the suffix of the backing slice before mapping
edges to typed hits or misses. The original entry starts at zero.
Selection uses absolute offsets and checks cancellation and budget
before asking for the next item. The same fixture evaluates 19 edges
on success and 18 when stopped after 19 debits. All 21 interruption
points leave the graph unchanged and allow an exact retry. An isolated
instrumented sweep varied the prefix length `p` from zero through 27.
For each limit below `p + 4` return cancellation and budget errors in
separate runs. All 980 refusals preserved the mutation revision and
retried exactly. With `k` paid debits the observed predicate calls were
`min(max(k - 1, 0), p + 2)`, including the successful retry.

The graph unit test `a_typed_suffix_filters_only_the_requested_physical_edges`
counts actual predicate evaluations across forward and reverse reads,
absent relations, missing nodes and offsets beyond the last edge.

Repeat the paired 18 tests above with a counter inside the graph's
outbound predicate for the three dependency types. Measure its delta
and the dependency loop iterations around each version eligibility
check. Compare each visit individually. The figures include misses.
The loop iterations match on both revisions. Only the child has one
predicate evaluation per iteration.

| Phase | Version checks | Filter evaluations on 6cad47e4 | Corrected evaluations | Extra prefix evaluations removed |
|---|---:|---:|---:|---:|
| Apply | 1,486 | 48,094 | 39,118 | 8,976 |
| Settle | 1,440 | 46,272 | 37,608 | 8,664 |

The ordered versions, fields, callback debits, held peaks and walk
filter widths matched across 2,634 completed calls. Including the
missed evaluations raises the **parent** peaks for declaration plus
version checks to 612 and 532. The wider partial peak was 1,159 in
both phases. The child reproduces the table above including 1,147
and the same 12 and 8 calls above 602. These measurements concern
filter evaluations in instrumented builds. They establish neither
a release timing change nor a bound on the entire operation.

### Independent recount at the #334 review

| Inventory | Guardian baseline | Reviewed #334 | Entries removed |
|---|---:|---:|---|
| Decisions | 14 | 13 | B1.7 |
| Mixtures | 8 | 8 | None |
| Copy or reuse | 5 | 5 | None |
| Fitting | 6 | 5 | B4.3 |
| Transitional | 10 | 9 (provisional) | B5.4 |

[Guardian's recount of 7dbc9f35](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7971230004)
accepted B1.7 and B4.3. The [provisional review of 12f372ef](https://github.com/chrishayuk/qlm/pull/334#issuecomment-7973661794)
counts nine transitional paths after B5.4. DB-70 covers the remaining
bare Token id lookup for K. At #334, B4.4 remained open because
`row_newton` still reached a distinct Newton step inside `descent::run`.
The public scorer hook was removed in 7493e987. The Python
callback audit remains separate. B4.5 tracks the decoder's damped Newton solve. No credit is claimed for sharing
arithmetic, reducing loop counts, or recording extra witnesses.

### 23 December implementation candidate

The [independent assessment of main](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7984956790)
counts 13 decisions, eight mixtures, five copy or reuse mechanisms, five
fitting paths and provisionally nine transitional paths. This candidate
starts from main at `345a495e`, including #336, #338, #337 and #339.
The independent combined review and any count changes are pending.
The public scorer hook in the earlier inventory was removed in 7493e987.

### Ordered operand uses

DB-77 concerns explicit invoke templates passed to the compiler. The cycle
normally suppresses repeated step content within a derivation. The compiler
also accepts supplied templates with repeated content. These are distinct uses
even if the two calls have identical arguments. On `cc64c8f0`, exchanging two
such producers and relinking their consumers changed the emitted capability
ID. The ordering tie was resolved by physical step index.

The compiler now follows ordered operand references from the sole result in
breadth-first order to rank equal producers. It enqueues each step once.
The pass visits each operand once and uses one extra machine word per step.
It reuses the output vector as the queue. Readiness and primary content order
stay unchanged. There is no additional execution step or persistent index.

`cargo test -p qlm-synth --test promote uses::` checks all 14 live assignments
of two producers to four operand positions, with both independent pairs
permuted and an input edit. The control compares two equal calls with separate
uses against two equal calls with crossed uses. Their template IDs agree.
Both graphs also add the second input at the end, keeping both arguments live.
After reloading the template, redirecting one producer and recompiling changes
the answers from 27 and 27 to 47 and 37 at fixed inputs. Restoring the edge
recovers the template bytes, program ID and answer. Each compiled operation
passes through JSON before execution. No running program is mutated.

Existing programs load unchanged. Recompiling a tied template can yield a
different capability ID. Keep the original graph and provenance for historical
replay. Never redirect a stored ID to a recompiled body. No template ID, format
or runtime budget changes. This corrects deterministic compilation and earns
no inventory retirement. General live reference continuity remains open.

## B1. Decision policies

| ID | Source or decision | Disposition and evidence required |
|---|---|---|
| 1 | CountedGate | Fine and coarse hit counts with backoff. Compare unseen keys and remove the unused minimum only with a format decision (DB-19). |
| 2 | Slot lambda | [Resolved slot weights](selection.md#resolved-weights-in-the-model) proposed for independent review. Require one resolved weight per address in the section or a common fitted rule for both gates. Preserve explicit zeros, missing conditions and sparse support. Remove the duplicate slot index (DB-76). |
| 3 | Exact mixture | Fixed log interpolation and probability gating have different units. Test floors and empty rows before deleting their separate policy dispatch. |
| 4 | Copy threshold | Clipped evidence governs whether to copy. Keep threshold equality and unknown forms in the parity controls. |
| 5 | Block route | Selects earlier nodes with residual mass for no read. Preserve positive-only top-k, ties and the plus-one denominator. |
| 6 | TemplateScorer | Scores derivations from checkpoint data. Require native session parity and addressable provenance for each alternative. |
| 7 | PyReadPolicy | Removed registry, scorer callbacks and session injection. Require typed legacy refusal before mutation, native parity and independent stage checks. |
| 8 | Capability address | Scores capability IDs, including unseen IDs. Keep ordered offers separate from evidence that a program ran. |
| 9 | AnswerTable | Conditions output probabilities on status. Distinct from 8's program choice. Test shared outcome selection with missing status and smoothing. |
| 10 | E3 table | Acquired graph feature keys feed separate gates. Compare with 1 and B5.1, including absent keys and vocabulary changes. |
| 11 | Reuse branches | Learns mass for two sets. Preserve odds, protected rows, empty sets and clipping in the shared selection. |
| 12 | Clause choice | Produces weights on graph links before word pooling. Require occurrence-level interventions and revision replay. |
| 13 | Fixed redistribution | Preserves addressed mass. Shares the member choice with 11. Zero outside movement is a different constraint from learned odds. |
| 14 | Selected contribution | Can move the entire row, unlike 13. Compare omitted, zero and fitted strength on identical offers. |

## B2. Mixtures

| ID | Source | What must survive a common policy |
|---|---|---|
| 1 | Exact memory | Probability floors and scaling before evidence, including the linear probability variant. |
| 2 | Mask terms | Ordered additive terms only for seen and eligible outcomes. Test a repeated word under edits. |
| 3 | Spelling | Alternative log masses add as probabilities. Keep collisions and continuation masking. |
| 4 | Story correction | A class retains its total. The shared class reduction preserves the old shifted-log arithmetic. Check decay, singleton and empty classes. |
| 5 | Evidence read | Clears selected outcomes and uses a running log-add total. Test input floors and extended rows bitwise. |
| 6 | Reuse | Gated mass for the set, then relative weights within it. Check untouched outcomes and empty complement. |
| 7 | Clause | A distribution over clauses. Inference writes links. Its old word redistribution survives in test-only comparisons. Keep graph and consumption controls separate. |
| 8 | Selected | Member redistribution then optional global evidence. Compare each intermediate row and the final probability. |

### B2.1/2/5/8 application and admission (DB-65)

The parent `adab8b4d` had a log-linear function for exact, mask and
selected terms and a separate floor, scaling and reduction sequence for
evidence. The mask and selected readers each decided whether to bypass
application. Those two bypasses and both application sequences are gone.
All four now submit ordered terms to `Selection::apply_ordered`. Probability
mixtures and log scores use the same proposal construction, admission
and strength scaling. They retain their respective units and floor stages.

| Offer | Gate and empty case | Terms and reduction |
|---|---|---|
| Exact log-linear | Always, including zero or negative strength | Floor the memory probabilities before taking logs. Record every term. |
| Mask | Closed before the configured END. An open empty mask normalises. | Only marked IDs contribute. Reporting and prediction use the same activation test. |
| Evidence | Always | Clear the requested terms. Floor input logs before scaling. Keep running log-add order. |
| Selected additive | Positive strength and nonempty members | Keep ordered unique IDs. Closed and empty offers preserve the parent bits. |

The integration tests in `crates/qlm-block/tests/evidence_read.rs`
compare direct formulas for the prior applications, including 32 seen
patterns, empty sets, cleared and extended rows and a case where the
two orders differ in bits. The reduction tests require no iteration or
attribution for a closed gate and ordered attribution for repeated IDs.
This removes independent application code. The strict inventory still
counts eight policies pending independent review of their remaining
semantic differences and frozen parity.

### One support for observation, application and likelihood (B2.6/8)

At `7dbc9f35`, Reuse built a candidate partition to decide whether to
make gate inputs. Its private `combine` then prepared the same partition
a second time from a separately supplied row. Evidence scored the same
candidates again. Fitting computed its own allocation of member and
outside mass.

Engine removed `Branches::of` and `Reuse::combine`. Selection captures
the ordered scores and protected outcomes against one borrowed row.
The graph observation and prediction use that same partition. The
selected read supplies weighted member terms directly. The fitted
likelihood and calibration consume the same allocation as prediction.
Only the observed conditional normaliser is evaluated on a fit hit.
Check `fit_and_prediction_assign_the_same_mass_with_their_original_rounding`,
`protection_and_empty_mass_precede_gate_validation`, `reuse_fit` and
the closed-gate witness edit. Compare the parent's fixed-weight losses,
gate credit, candidate evidence and both intermediate and final rows.

This deletes a repeated decision and a separate fit calculation. It
does not eliminate the learned odds or the fixed-mass constraint.
B2.6 may transfer mass to a complement, including for one member.
B2.8 preserves member mass, skips a singleton and can subsequently offer
global evidence. Only the learned partition requires sorted in-range
members. Keep both policies in the strict count.

The candidate removes the separate log-score entry and its FULL and
POSITIVE policies. Probability, log scores, numeric continuation and
selected evidence express the open and empty cases with the same
`Opens`, `Empty` and `Selection` types. The two-step admission test
counts eligible alternatives on a single partition. A transferable
complement contributes one choice. Without it, one member alone cannot
move mass. A required transfer with an empty side has no choices.
The learned odds, protected rows and original rounding orders remain.
See `admission_counts_the_complement_only_when_it_can_receive_mass`
and `protection_and_empty_mass_precede_gate_validation`.

## B3. Copy and reuse

| ID | Source | What is still distinct |
|---|---|---|
| 1 | R28 | Consumes attached suffixes. Check repeated spans, equal forms with different followers and unknown surfaces. |
| 2 | Story | Depends on sentence history, repetition and admission. Test deletion and replay with origins before replacing memory. |
| 3 | Rules (section version 1) | Follows relations under the short document limit. Retire only when a shared read passes the frozen relation cases at document length. |
| 4 | Reuse v3 | Picks a winning span per form with different boundary rules from 1. DB-67 requires the same stored witnesses and both outputs. Keep LI-10 open for lost alternatives. |
| 5 | Clause and selected | Membership and source competition precede pooling. Preserve distinct Token witnesses and the shared-form exclusion baseline. Changing that exclusion requires semantic review. |

### Copy addresses in the occurrence order (#365 follow-up)

Copy and reuse borrow the directed order through the working graph's occurrence
path. Copy used to walk the token sequence again, rank predecessor scores and
build a hash map to recover the original order for the reduction. It now selects
eligible successors on the validated path. The query comes from the path tail.
The ranked address and the occurrence projection use the same provenance check,
key lookup, arithmetic, bias and finite-score check. The occurrence projection
keeps the predecessor position and never ranks. Its caller cannot supply a
different graph.

The follower's origin can exclude an address. Detaching a form can instead
change run evidence. A detached sentence boundary can break the lexical match
while the structural span across the boundary survives. Keep both measurements
and the individual occurrences. The graph tests permute all seven tokens under
two provenance policies and two score regimes. The copy fixtures check both
output rows, empty witnesses, restoration and fresh construction.

B3.1 and B3.4 still make different admission, evidence and redistribution
decisions. This removes redundant order discovery and ranking. It earns no
whole-policy retirement. Engine still owes independent controls before changing
those decisions. No checkpoint or allowance changes.

### Directed rule destinations (B3.3, B5.10 and DB-41)

The parent `92174c0d` represented the same links as ordered witnesses
and one 64-bit mask per address. It counted bits, then walked each bit
to update a private array of winning weights. The mask, bit traversal
and maximum array have been removed. The bounded graph walk still
supplies the ordered source and destination pairs. Gathering counts
distinct destinations per address with one temporary mark per Token.
A mark stores the address that last visited the position. Both callers
supply each address once. The count is independent of vocabulary size.

The walk and the rule read now use `Combine::destinations`. The latter
retains the maximum by **directed position** before summing in position
order, irrespective of allocation order. All contributing paths are
reported before pooling, including vetoed paths at zero mass. Redirected
sources reaching one endpoint count once. Equal forms at separate
endpoints remain separate until the copy proposal. The temporary map
has at most one entry per addressed Token. Its byte cost can exceed the
old fixed array. No latency or memory improvement is claimed.

The occurrence search also drops its private winner and best-veto
reductions. The native ordered minimum consumes the incumbent, current
trial and vetoes in that order. The same minimum selects additions.
The trial sink still sees drops in order, outside the choice. A refusal
discards the round. The search still defines its own growth, trial
description length and stopping rule, so B4.6 remains distinct.

Run `cargo test -p qlm-block --lib occurrence::` and
`cargo test -p qlm-wgraph --test policies`. The internal 4096-Token
fixture addresses positions 64 and 4094 with three paths. It checks
endpoint identity, duplicate rules, final mass, unchanged revision and
one-short Token and path limits. The trial fixture checks all 1800
ordinals, ties and both budget and sink refusals at stage boundaries.
The v1 public admission limit remains 64 Tokens. This is no evidence
that the frozen WRRU tasks run at document length.

A redirected forward link can change a Rules prediction while leaving
the Reuse suffix evidence unchanged. Conversion to suffixes alone would
therefore lose a real intervention. Retain both policies and both
checkpoint forms until the DB-41 relation and search exit passes.
No B3 or B5.10 count reduction is proposed.

### R28 and the graph entry (B3.1, DB-67)

The public Rust functions `qlm_block::copy_read::read` and
`qlm_wgraph::occurrence::Span::resolved` have been removed. This breaks
source compatibility for callers supplying arrays. The former entry
selected positions, compared identities and scored a caller's history
without reading a graph. No production caller in this workspace required
it. Packages outside this repository may need migration. Checkpoint
data, CLI, content IDs and the declared physical bounds stay unchanged.

For inspection use `CopyRead::new(params)?.reading(&graph, position)`
at a prepared position. Use the session's Token order, provenance,
form links, dense address rows, the latest running evidence and the
configured position evidence row. A missing form matches nothing.
The first running row starts at zero. Inspection neither appends missing
rows nor creates lexical links. To inspect spans use
`graph.occurrences_in(relation, width, limit, input_width)?.runs(depth)?`
and `at(follower)`. Supply the actual document and vocabulary limits.
The read distinguishes an extended input from END. On nonempty histories
at positive depth, first call `graph.prepare_runs(relation, demand)` with
the required depth and dimensions. Only this writer computes or extends
spans. Missing, shallow or invalidated support refuses inspection. The
cycle prepares the relation before the read. Reuse fitting now declares
its candidate in the composition, resolves the same vocabulary rows and
observes the actual terminal input. It reads the candidate statistics
again from the prepared graph. Measure that added read separately.

R28 no longer reconstructs an evidence history with sentence and word
counts. It validates each observation on the occurrence path, accumulates
mass from that path's followers, and settles on the same Token handle.
The second sequence reconstruction at settlement is gone. The bilinear
candidate filter still validates order independently. Reuse and R28
retain different score and boundary policies, so all five copy policies
are still counted.

The array oracle lives only in `tests/cases/flat_copy.rs` in qlm-block.
The `copy_read` test runs the graph entry against the oracle and the
original independent numerical fixture. `compose_sections copy_cases`
checks settlement and replay against the oracle. Graph controls cover
a missing origin on the query, missing preparation, malformed width,
extended input, distinct unresolved forms and detached edges.

## B4. Fitting

| ID | Source | Disposition |
|---|---|---|
| 1 | Golden section | Value-only evaluations. Shares the interval driver with 2. Test exact evaluation order and cancellation. |
| 2 | Bisection | Uses a signed derivative. Replacing it with 1 changes trials and fitted weights. Keep the two rules counted. |
| 3 | Selected likelihood | Proposed retirement in this branch. The native conditional objective serves both fitters and clause reporting. Check class mass added before the evidence, gradients and frozen records. |
| 4 | Value Newton and L-BFGS | Both use `row_apply(RowOpts)` and the shared `qlm_wgraph::descent` driver. Cholesky Newton and L-BFGS remain distinct directions. The row-specific entry points and duplicate method enum are gone. |
| 5 | Decoder Newton | The decoder’s iteration and backtracking loops are gone. The shared driver retains active-set projection, the pivoted damped solve and the projected gradient fallback. The 345a495e controls are `decoder_backtracking_exhaustion_and_cancellation_match_main` and `decoder_projected_fallback_and_stall_match_main`. They pin the returned weights, every callback and the iteration log. |
| 6 | Occurrence search | Ordered trial selection now uses the native minimum. Discrete growth, trial accounting and stopping remain distinct. A continuous gradient cannot replace this search. |

### Numeric application and the directed Token order

The value read needs the offer at the last occurrence. Fold the shared
directed chain, checking all Token surfaces and refusing malformed chains.
Count both the membership pass and the ordered visit. The projection
retains no vector for a value-only application or an open spelling.
A Boolean status query needs the question words. Reserve the node IDs,
String headers and UTF-8 bytes in addition to the kernel rows. Compare
the reservation with the capacities actually retained during application.

The 256-Token control in `tests/cases/numeric_offer.rs` checks both
modes and a broken link. The existing width limit applies unchanged.
A Boolean application whose text alone exhausts that limit must refuse.
The word-start derivation and push transition still use complete
frames. Their scratch and allocator overhead are separate obligations.

## B5. Transitional state

| ID | Source | Required exit |
|---|---|---|
| 1 | E3 opt-in | Single graph source for the gate features, including a missing-feature refusal and intervention test. |
| 2 | ReadPath::Array | Proposed [incremental path retirement](state.md#incremental-session-migration). Verify the shipped API, warm and cold interventions, exact graph limits and parent parity. Batch kernels still use arrays. |
| 3 | Source::Text | Closed segments must have recorded mentions or explicit pending state. Open segments need bounded provisional evidence. Exercise budget, boundary and edit cases. |
| 4 | Single-word number test | Proposed retirement. The observed Token addresses a lexical class in the frozen word index. Only the reporting filter examines a future spelling. |
| 5 | Story arrays | Recover sentence membership, origins and decayed evidence from edited graph state. Compare history rebuilds. |
| 6 | Sentence arrays | Replace positional state as an authority. Check both exact unedited parity and intervention dependence. |
| 7 | Discarded distribution region | Prove retained consumers can address needed state after the region closes, with no dangling endpoints or uncontrolled growth. |
| 8 | Standalone slot, spelling and value sessions | Collapse duplicate state transitions into ordinary session operations. Test partial words, repeated mentions and budget failure. |
| 9 | Copy-read/1 fallback | The missing provenance field denotes the historical fitting semantics. Do not rewrite old model data or silently assign the current meaning. Require explicit migration or refusal before removing the fallback. |
| 10 | Two occurrence forms | Same dependency as B3.3. A single section name does not retire a second interpreter. |

### B5.8 composed spelling, slots and values (DB-6, proposed retirement)

The 23 Dec candidate removes the second document graph, manual base
rows and direct session reads. Spelling now uses the composed session’s
Token order, word region, settlement and replay log. Python section
writers take immutable spelling data. See [caller migration](../SECTIONS.md#spelling-in-a-composed-session).
The follow-up removes the production slot clock, span buffer, read key,
carry state, caller-written slot session and mutable value session.
`tests/common/slot_reference.rs` retains the old driver for fixture and
parity checks only. It is compiled solely by integration tests and cannot
supply model sections. The composed slot reader continues to use directed
slot support. `SlotView::weights` now propagates refused addresses.
See `bound_slot_paths_follow_identity_before_word_projection`.

The numeric kernel retains only frozen configuration and the sign id.
Each read borrows a projection of the graph. Settlement checks the
current offer for support and returns the state to write. No previous
read seeds a support set. Compare the frozen value distributions in
`quantity::read_tests`, including continuation, with composed numeric
prediction, unscored pushes, edits and replay. The old fixed slot boost
has no composed execution contract. Its data remain decodable and its
standalone inference API is gone. See [migration](../SECTIONS.md#slot-and-value-reads).

Engine proposes B5.8 for independent review. Require exact retained
behaviour on the merged stack, including ambiguous focus, repeated
mentions, exhausted assignments, sign continuation, open words and
retry. Keep DB-6 open until that review. No change to LI-10 through
LI-12 or the DEL4 promotion decision.

`spelling_is_on_the_replayable_document` covers partial and completed
words. `spelling_copy_uses_directed_occurrence_order_for_groups_and_age`
checks directed order, renumbering and malformed history at fixed weights.
The independent review of this change remains pending.

### Standalone end-of-word refusal (DB-6)

**Open until integrated and independently checked.** At `49e0dccb`
(runtime unchanged at `5ce61619`) a failed standalone word completion
can discard the unfinished word. With insufficient dense storage the
document also appends a Token without the spelling rows. This requires
lowering the private graph budget after SPELL. The supported interface
cannot change this budget mid-word. Its caller-supplied extended ID cap
already refuses before mutation.

The standalone exit test on #339 becomes
`composed_eow_refusal_preserves_the_word_and_retries_exactly` in
`tests/compose.rs`. Admission checks the retained dense rows and sequence
edge before the session can discard the word. Restore either budget after
two refusals and compare against uninterrupted execution. Keep the extended
ID and checkpoint word limits independent. Review this regression on the
combined revision before closing the spelling item.

### B5.4 removal of the live single-word parse

At `dfa63ca2`, E3 called `NumericStep::is_number` on the last string
of the word stream. That created a second text frame, tokenised it,
parsed mentions and built records during prediction. The target filter
used the same entry. Both the entry and this extra frame are gone.

The composition's immutable vocabulary now owns both directions of
the word index and a lexical class for each base id. Construction uses
the existing segment reader and question filter with this model's
lexicon, tokenisation and arithmetic limits. The single lexical item
is its own question segment. This is a lexical feature only. It makes
no assertion about the word's role, referent or value in context.
The newest Token addresses the index directly. END takes precedence
over a completed spelling. The spelling takes precedence over the
base id. No optional Form edit changes the Token's observed id.
An absent or invalid Token cannot supply a class.

Preparation scans the vocabulary once per composition, including for
models requesting only diagnostics. It shares one number-word map
across the scan. Storage adds one bool per base id plus any per-id
errors, shared across sessions and replay. Preparation does not reject
an unused class on a scaling error. Reading that id returns the error.
The report-only `RowPositions::Numbers` can still parse a future spelling
with no base id. Prediction never calls that filter.

Run `cargo test -p qlm-block --test address_gate --test compose_numeric`.
The live K test checks both skip policies, open segments, a multi-piece
word, a word after a question outside the frame, spelling and END.
An open-sentence edit and a transition-count change refuse. A legal
Token edit outside the frame changes the key and weight and matches
fresh execution and replay. Detaching a Form alone retains the lexical
key. B5.1, B5.3 and LI-3 remain open. The implementation changes no
checkpoint, addressing feature family or budget.

### DB-46 and the boundary of B5.2/5/6

The production Token append sites fall from two to one. The standalone
document previously called `Graph::add` and planned its own successor.
It retains cursor and budget validation and delegates appending to
`token_graph::push`, which also serves block and story sessions. A
document observing a story validates the new node and never appends it
again. The structural inventory removes the document allowance.

An append carries the graph handle and exact Token ID up the current
call stack until the caller supplies its text policy. It has no entry
in session state or the transition log. Lexical completion consumes it.
Standalone appends now record `lexical.unresolved = NoTextPolicy` on
each occurrence. This is an intentional graph change. It adds one
attribute and its index entry per Token, so standalone mutation revisions
and interned type numbers can change. It creates no form, edge or dense
row. A composed push still completes after origin and sentence writes.
There is no provisional cause to erase or to leak when a form is detached.

Check `token_graph` for equal tokens across END, story and document
agreement, graph and array prediction parity, repeated reconstruction
and exact refusals. Check `compose_forms` for the underlying cause
attribute on unresolved Tokens only, spelled identity and replay.
Require independent verification before retiring DB-46. This deletion
does not remove array-mode execution or the story and sentence histories.

## Remaining deletions and compatibility boundaries

Engine owns these implementation exits. Delivery verifies each source
against the named application boundaries. Keep all current counts pending
independent assessment.

| Register | Implementation to retire | What must survive |
|---|---|---|
| DB-65 and DB-68, B2.1/2/5/8 | Source-specific proposal construction and two summation orders after shared log-score admission | Verify matching intermediate terms, attributed evidence and final rows under edits and replay. Preserve both summation orders wherever switching order changes bits. |
| DB-65, B2.3/4/6/7 | Private decisions about collision mass, class retention, set odds and links | Spell collisions sum probabilities. Story classes preserve their totals. Reuse moves mass between sets. Clause links must remain available before the word read. Keep each constraint explicit until one contract replaces the separate applications with exact observations. |
| DB-67 and DB-73, B3.1/4 | Independent traversal for copy and reuse | The stored relation supplies both projections. Retain causal tests for detached forms, END and distinct followers, and measure peak space, preparation and every prefix. The projections still differ in admission and scoring. |
| DB-41 and the exit in `occurrence/form.rs`, B3.3 and B5.10 | Short-document rule interpreter and search | A single relation-following read must pass the original WRRU cases at document length. Workbench checkpoint `072b4119` exercises Rules version 1 with 64 tokens. The nine frozen Reuse version 3 configurations cover 4096 tokens. Delivery reports two with explicit run limits. Neither panel substitutes for the other. |
| DB-59, B5.9 | Inference of the old fitting provenance from an absent field | Verify the format-2 DEL4 re-declaration `df079e6c`, which omits `fitted_under`. Keep historical fitting provenance distinct from execution semantics. No rewrite of B2Y. |
| DB-46 and B5.2/5/6 | Independent array authority after the shared Token append | Require one form or an explicit cause per occurrence, including standalone sessions. Check story membership, replay and admission before retiring array reads. Public block sessions, model execution, fits and Python callers must migrate with their explicit limits. A second writer deletion alone would not retire the array path. |

The count of eight mixture policies therefore cannot fall just by
counting the number of summation functions. A change to the set of
eligible candidates, order of accumulation or interpretation of a
checkpoint requires its own review.

## Binding and occurrence integrity after 7164981f

The graph inputs for a run are the ordered Tokens, their boundaries and
their live Form links. The five `occurrence.*` fields hold the derived span relation required by both consumers.
Only the graph's run writer can populate them. Public graph writes, removal
and relabelling of those fields refuse before mutation. Batched cycle writes
reject reserved names during preflight. Unregistered field IDs also refuse
because a future intern could otherwise give an earlier write a reserved
name. Change the source links to intervene. Their checked pins invalidate
the projection on demand. Inspection cannot repair it.

**29 December 2026:** `Graph::repair_runs`, described below, was deleted (K-8).
No engine path called it. A damaged relation is still refused.

Ordinary `Graph::prepare_runs`, including every composed preparation,
propagates detected corruption. An absent or stale projection can still
be prepared. For recovery, `Graph::repair_runs` validates the source
sequence first, rebuilds a malformed derived relation under the same
limits and returns the fault it repaired. A sound, stale or absent
projection is left unchanged with no fault returned. A failure is an
error, including a damaged source path or insufficient graph budget.
Repair is explicit maintenance of derived state, never a logged
semantic edit or a fallback during prediction. This checks faults
detected by the relation reader. It does not establish the integrity
of arbitrary memory corruption or recompute every stored length.

At 1,024 occurrences, inject a missing, duplicate or fractional pin
and a missing or fractional match. Ordinary preparation refuses and
preserves state and revision. A one-short repair also preserves both.
Verify the reported error, exact restored spans and idempotent retry.
A removed source link still produces the distinct preparation error.
The DB-67 review still requires cold parity and measured preparation costs.

During unscored settlement a read-only consumer can still require more
history or a smaller token limit than a writer (S1). Restore the combined
preparation contract for a group with writers. Admit that work explicitly,
run only the writers, and leave groups without writers idle. Compare the
stored depth and refusal position against 98d50b76 separately from the
newer settlement debits. A custom group is needed for this case.

For repeated resolved holders, each directed observation keeps its own
request even when only the last one writes the current binding (N1).
At 475f174c the earlier holder could move independently, but moving
the last holder cleared the old slot despite surviving support. An
unchanged earlier holder also collided with the later write at the same
tick. Both outcomes reconstructed exactly, so replay alone missed the loss.

A move now checks the original directed target links in observation order.
Only an earlier request for the same target occurrence, end, class and tick
that still resolves to the old holder can replace the departing head.
The last such survivor uses the ordinary binding writer with its own
ordered pins. A covered restatement records a check and leaves the later
head intact. A different tick cannot authorise a same-tick replacement.
The tests move each of two and three duplicates, restate each remaining
peer before and after, inspect both live values and revisions, interrupt
the split at each cancellation point and protect a later independent write.
Only the existing edit transaction and log participate. Conflicting writes
outside this case remain subject to the normal version refusal.

At c4636e39 a later independent write to the original holder revealed
another difference. Redirecting a covered mention updated the destination.
Redirecting the mention responsible for the superseded effect did nothing.
The correction applies the [same destination rule](deferred-commitment.md)
to both. Use the existing supersession cause and logged identity change.
Keep the old effect as history, check the new endpoint at the original
tick and refuse a conflicting destination atomically. This changes which
historical corrections take effect. It adds no wake source, fitting path
or version system. Chained execution remains a separate open gate.

Recording each request can increase graph use and expose an existing
limit. For a numeric identity
set, an ineligible alternative now refuses the demand. Eligibility alone
can neither choose the remaining candidate nor turn an unsupported result
into an observed value. These are intentional corrections under rule 5.
Compare equal edit counts in both orders with the same holder, varying
only the requested endpoint. Require the two supported words to reverse
their relative likelihood, independently of the top word.

The matched H1 test cycles the order of direct and indirect starts
through a shared stale head. Only that support disappears. Keeping N1
requests raises the number of fixture documents that exhaust 64 nodes
from six to seven. Check atomic refusal there and at a full graph for
every edit. Use 128 nodes in every scored intervention arm including the
unchanged control. These ceilings belong only to the fixture.

The supplied-reference control in `tests/invoke.rs` requires the existing
acquired double to return 6, 10, 6 for selected values 3, 5, 3. Each old
input and product must leave the ordinary operand set. It does not show
autonomous demand. Run `compose_measure verify-arms` with the frozen
COMPOSE-005 inputs to require answer gain, greater gain than the rival,
and rival gain on redirect per question. All three held on all 512
questions here. Both output streams matched the archived baseline.

No strict retirement is claimed for this work. Guardian reassessment and
the separate chained execution and ordinary admission checks remain open.

## Verification gates

Report predictions, graph state and operation traces independently. The
ordinary numeric fixture supplies the statistical token 4. The observed
control has the same token and no resolved use. A later goal consumes the
earlier Result in a candidate. This demonstrates neither autonomous
generation nor a winning acquired computation. Reconstruct from the
recorded Next and Push transitions in fresh processes. Keep the historical
unlogged-bind failure and original eight missed late writes visible.

DB-23 still requires bounded chained wakes and full dependency metering.
Cancellation here covers the binding edit, including partial execution. DB-67 and DB-73 require cost and exact replay on the
graph relation. Keep the strict counts open until the independent audit,
including causal interventions and frozen checkpoints on the precise
candidate. The component checks cannot establish compatibility of the
combined tree.

### Shared target edit admission

DB-74 records the eight typed, atomic refusals from 12f372ef. Relationship
Research changed the mention shared by the two ticks. Both versions depend
on that target. Restating the target refreshes the use of 7. Redirecting it
changes the current class-1 slot of 17 to 9 at tick 3. The historical pins
remain readable, stale uses lose eligibility and the unrelated class-0
head and its pins stay unchanged. This differs from a holder correction
at the earlier tick.

| Holder occurrences at tick 2 | Restate reads | Redirect reads |
|---:|---:|---:|
| 1 | 698 | 828 |
| 2 | 932 | 1060 |
| 3 | 1176 | 1305 |
| 4 | 1433 | 1563 |

At a 200-token limit the per-edit read ceiling is
`200 * nodes_per_token + 2`, shared across affected requests. With
the ordinary coefficients this gives 602 reads and 1,600 held values.
An edit reserves against the cumulative counter plus one edit's ceiling.
Arithmetic overflow now refuses before mutation. Held storage is a peak.
No limit was increased. The independent panel refused all eight at 602,
with only extra scratch, and just below the required read coefficient.
All eight succeeded at the first sufficient coefficient and at 9,602.
All 40 replayed. The separate exact limits also admitted eight and
refused eight at one read less. These are measured charges for this
fixture. DB-75 tracks work outside these charges.

For this panel only, the measured restatement cost for n ≥ 2 follows
`483 + (13n² + 423n)/2` reads, plus `126 + n` for redirection.
Duplicate endpoint checks on an unchanged graph and repeated covering
scans overlap. Any sharing must preserve the distinct ordered uses,
invalidate on writes and charge retained scratch. Standard admission
and the bound for the whole computation remain open.

Graph::relabel_edge now permits only the in-place toggle of the single
unqualified Token-to-Form link between active and detached. Retyping
a dependency or forging one via this API is refused. This narrows the
public Rust mutation contract. The graph still exposes other low-level
construction methods. The protected occurrence projection remains a cache.

An independent later assertion owns the current slot at its destination.
Restating the same holder after that assertion advances the mention revision
and makes the earlier effect historical. The later assertion does not depend
on that mention, so it remains current. The restatement neither withdraws
that head nor replays the old binding. A correction to a different holder
still checks the new destination at the original observation time.

The proposed change shares a single ordered scan across shadowed requests
that precede one superseded writer. It keeps the ids of eligible preceding
requests in the scan's scratch allowance. Each request still decodes its
own roles, checks its own status and resolves its own holder. The proof
requires the same target mention, class, end, tick and resolved holder,
and a different holder mention from the writer. A second writer disables
sharing. Every graph write discards the proof, including a pending check.
Maths repeated the public session edits on 7d9dbbe2. The table shows
charged reads for one restatement or redirection of the shared target.
The 64-holder restatement decodes 65 distinct requests once each,
down from 2,142 decodes. The holder pins remain separate.

| Holders | Restate at 12f372ef | Restate at 7d9dbbe2 | Redirect at 12f372ef | Redirect at 7d9dbbe2 |
|---:|---:|---:|---:|---:|
| 4 | 1,433 | 1,036 | 1,563 | 1,170 |
| 8 | 2,591 | 1,268 | 2,725 | 1,414 |
| 16 | 5,531 | 1,828 | 5,673 | 1,998 |
| 32 | 13,907 | 3,332 | 14,065 | 3,550 |
| 64 | 40,643 | 7,876 | 40,833 | 8,190 |

All 16 exact limits admitted and all 16 one-read-short limits refused
atomically. All 80 sampled cancellations allowed exact retry and replay.
For the measured sizes from two through 64, charges still follow
`n² + 46n + 836` for restatement and an additional `3n + 122` for
redirection. At 64, independent owners resolving the same Entity
account for 5,768 of the 7,876 reads. These measurements exclude
unmetered work. At 64, five alternating trials per operation on a shared
machine gave median restatement times of 63.72 and 63.04 ms, redirection
62.61 and 61.87 ms, respectively. The child was faster twice for
restatement and three times for redirection. Timing does not establish
a speedup. At 32 the child was slower on all five restatement trials.
All 32 ordinary-budget refusals triggered one internal replay each.
For 64 holders these refused calls took 12.032 and 11.775 seconds.
DB-74 stays open.
Even the four-holder case exceeds 602 in both directions.

### Causal follow-ups for the provisional review

The removal rows in GRAPH-DEPENDENCE-001 now require a lower target for
identity, slot, joint and full removal. A refusal fails the test. The
holder-only alternative preserves every log probability. The new-only
alternative raises the first and third target probabilities and lowers
the second. Replacing the second parent lowers the target. These are
regression expectations from the existing open fixtures. The population
and model inputs have not changed. Report fields for expectations and
direction accuracy change. The separate frozen verify-arms run still
needs its external checkpoint and observations.

The new LI-1a fixture uses an asserted identity and a different, unique
Entity labelled with the same word as the mention. Before the correction,
deleting the mention head changed the predicted slot value from 4 to 3.
A retained state_of link to the identity revision now blocks both a
namesake and an older mention from taking over the focus. The read loses
support, while a direct Entity path still reaches 3. A sham preserves
the row and restoring the head restores the original offer. This is a
raw graph fault control. It does not establish the result for simultaneous
loss of every trace of the previous identity, nor does it remove explicit
word-keyed queries. DB-75 includes the remaining traversal cost.

### LI-1a and LI-12 after 7d9dbbe2

The earlier head blocked namesake substitution on the focus. On the same
fault it treated an exclusion as absent, so a read from Entity 5 could
offer Entity 2 despite excluding a mention of 2. The checked scope now
distinguishes a detached head from a genuinely absent key. A detached
focus supplies no start. Every start also excludes its referent from the
other starts. A live start with a detached co-focus or explicit exclusion
therefore refuses with `Dependency`, independent of word order. All surviving reverse links are
checked before classifying the detached head. A malformed revision relation
returns the identity history error regardless of the order of those links,
before looking for an earlier mention or a matching label. The public convenience read returns
an empty offer. An unrelated address remains readable. The first draft
refused even when there was no start, aborting the identity-removal
prediction in GRAPH-DEPENDENCE-001. The test still requires a complete
prediction with lower probability for the original value. Removing both the head and its reverse ownership still
leaves a surface-only Token. LI-1a remains open.

Before the change, a marginal read wrote every version supporting a word
to every destination of that word in an assignment. In the supplied
two-hop test this recorded five versions on a destination reached through
three. A change to its sibling could then disable both supports. Now the
same ranking walk records the destination of each path for the demanded
word. The retention test at settlement still needs the union. Only the
destination's own versions reach its Support. Direct, tied and weaker
paths still count for provenance. A shared first hop belongs to both.
The resolved Token still takes the aggregate. The change corrects the
dependency edges of the existing slot step and leaves scoring, checkpoint
data and the step declaration unchanged.

Run `cargo test -p qlm-block --test compose_sections slot_destination_pins`
and `cargo test -p qlm-block --test slot_identity`. The directed graph
fixture revises each of six dependencies with both Entity orders. The
composed fixture uses ordinary pushes, logged mention edits and replay.
A same-endpoint identity revision makes only the affected Support stale.
The graph retains its old witness. Two child processes per correction
reconstruct the pushes and interventions using only token IDs, read
requests and the logical Token and Entity keys. Support records, their
eligibility and next-row bits must match the live session. The fixture
allows exactly 12 assignments (2 × 2 × 3) at that next read. Nine
refused the read during development. No production ceiling changed.
This proves selective eligibility of
each Support, not consumption of a surviving Support by a trained model.
The Token still depends on all its Support nodes. No new downstream
reader is introduced.

The temporary sets are built only for marginal settlement. For width W
the existing walk admits at most W destinations and 2W distinct versions
per assignment. A version may support multiple destinations. The sets
are drained as edges are planned and have at most 2W² memberships, the
previous worst-case number of dependency edges before deduplication by
destination. No second walk or persistent index is required. DB-75 still
needs physical accounting of temporary storage and eligibility visits.
Independent reproduction, generalisation and cost remain open.


### Integration evidence and superseded implementations

The code in main ae652cc8 matches the crates in 12f372ef. The latter
is the exact reviewed #334 head and includes #324 at 29cf333c.
[Guardian's final assessment](https://github.com/chrishayuk/qlm/pull/334#issuecomment-7974630031)
found all nine frozen refits bit-exact on the preview with 87bd557b.
That evidence applies to the preview. Verify the new corrections separately.

| Earlier PR and retained head | Implementation on main | Boundary |
|---|---|---|
| #326 2362ab05 | 1519ce0c carries the member projection and selected read. All four support tests survive. | Exposing a Token witness does not perform a downstream handoff. |
| #327 e4a1ddd5 | 11 of its 12 files match 1519ce0c exactly. Selection also integrates membership and identity dependencies. Later commits consolidate reductions further. | Arithmetic sharing alone retires no mixture policy. |
| #330 be239ec4 | 1519ce0c unifies the dependency writer. All six regression tests survive, with further corrections through 12f372ef. | Independent edit-driven resumption is covered. DB-23 still requires an ordinary causal chain. |
| #331 1be27eb7 | The committed-use protections and both refusal tests remain. Ordered role checks in invoke.rs and ordinary_result_use_reconstructs_from_the_session_log replace the supplied reference path. | Deliberate API change. The unlogged bind, direct materialisation and per-field revision counters were removed. The supplied statistical continuation does not establish autonomous production. |

The source of the follow-up is 7d9dbbe2 on 12f372ef, then the LI-1a
exclusion and LI-12 changes above. The first patch's binary Git diff
has SHA-256 `5f98d4bd71bd42cfc1197c1e71f5a0d64c0a5822ce0be9f479acb802492db493`.
The later patch retains the separate tests. No strict policy retirement
is claimed for this correction.

### Separate negative control for LI-13

Relationships tested two Entity alternatives leading to words 3 and 4.
The equal-weight raw offers were 0.5 each for [1], 0.75 for [1,1] and
[1,2], and 0.875 for [1,1,1]. Distinct keys had no contradictory support.
Repeated keys resolved to the same latest mention and admitted inconsistent
choices for one revision. With an assignment limit of two, the repeated
cases refused at four and eight. The 16 records across both allocation
orders and balanced and skewed weights were identical at 12f372ef and
7d9dbbe2, SHA-256 `ae9ceba02d5c342c7e83e4a5295e4bddd1db59864125e41b9b43faf3afa2b19b`.
This is supplied graph evidence. A blanket deduplication of word keys
would lose separate occurrences. This change leaves assignment construction
untouched pending review of referent identity.

### Shared endpoint validation within one graph borrow

DB-74 includes validation of the same Entity once per holder mention.
Before this change, resolving n different owners of one current Entity
repeated its complete incoming-edge and eligibility walk n times on
the same unchanged graph. The owner checks and the endpoint check
answer different questions. The correction keeps every owner’s history,
revision, candidate membership, weight and current status separate.

A shared-target wake can retain the last successful endpoint validation
during one immutable borrow, charging one held value. The graph and
endpoint must both match. Later requests in the same `resume` call can
reuse the proof until the next graph write. A separate call, a sibling
graph with the same counter or a different endpoint requires a fresh
check. Slots without a shared target retain no proof.
The graph, assignment order, execution and commitment rules are unchanged.

Run `cargo test -p qlm-block an_endpoint_check_shares` for owner rejection,
equal-counter sibling graphs, invalid endpoints and interruption. Each
outcome is compared to a fresh validation with no saved endpoint.
Run `cargo test -p qlm-block --lib shared_covering_is_exactly` to compare
one batch with individual wakes, which cannot share a proof. Check the
result, graph, mutation revision, work and effects with a sole writer,
two writers, the same holder and an intervening write.
Run `cargo test -p qlm-block --test compose_sections a_shared_target_reuses`
for independent current and historical pins, exact ceilings, one-short
rollback and replay.

Maths compared the endpoint-only patch on 7d9dbbe2 (binary Git diff
SHA-256 `a88c704af387977342ab378d8f52f88f69600087d2d3d0d16b084204f8797006`).
For measured holder counts 2, 3, 4, 8, 16, 32 and 64, the public session
charged 36n + 860 for restatement and 38n + 984 for redirection. At 64
the charges were 3,164 and 3,416, down from 7,876 and 8,190.
The two session peaks reached 341 and 342 held values. All 16 funded
cases retained the expected pins and current values and replayed exactly.
All 16 still refused atomically at 602. No caller limit changed.

Maths repeated the panel on the integrated source `624a4c9b` over
`8c93fd2e`. The same two formulas held at all seven sizes above. The
single-holder controls cost 698 and 828 reads. Both revisions recorded
session peaks of 216 held values through 32 holders. At 64, restatement
rose from 340 to 341 and redirection from 341 to 342. These peaks include
prefix construction. Charged reads fell from 7,876 to 3,164 and from
8,190 to 3,416 respectively. Work stayed at 8 and 12. All 16 exact
ceilings admitted the edit. All 16 one-read-short and all 16 ordinary 602-read attempts refused
atomically. Five sampled cancellation points per case gave 80 exact
retries with replay. These counts measure the stated panel only. Neither
elapsed work nor all physical traversals can be inferred from them.
DB-74 and DB-75 remain open.

### Relation-directed admission of shared-target edits

Engine proposes closing DB-74 on the one-to-four-holder fixture. It
does not change the allowance, occurrence identity or settlement rules.

The graph keeps one reverse adjacency per destination, grouped by
relation. Ordinals merge groups in the previous insertion order. Equal
edges still occur twice. Moving one edge or relabelling it changes the
corresponding reverse occurrence. The full incident walk still includes
unrelated visits. A version check pays one lookup even for an empty
relation, then each matching source and its relation validation. A
binding reservation uses the indexed state count and still charges the
entire version and value footprint.

The identity walk checks the entire chain. Each validated adjacency
proves that its predecessor has a successor of the same relation. Test
the head and every predecessor of a rejected revision for other incoming
successors. All 32 rejection patterns on five revisions are checked
against the complete current-version scan. Foreign, malformed and
branched histories must still refuse.

Within one mention edit only, an already written request can carry its
decoded fields and the holder of its last version across the identity
write. It cannot carry eligibility, referent resolution, a current head
or a proof of coverage. Invalidate every request touched by a settlement
edge, including a different peer. Seeking an earlier holder in a
multi-effect history reopens the graph. Compare the result, graph and
revision with a fresh walk after a peer changes.

| Holders | Previous restate / redirect | Indexed restate / redirect |
|---:|---:|---:|
| 1 | 698 / 828 | 360 / 441 |
| 2 | 932 / 1,060 | 473 / 550 |
| 3 | 968 / 1,098 | 496 / 573 |
| 4 | 1,004 / 1,136 | 519 / 596 |
| 8 | 1,148 / 1,288 | 611 / 688 |

The composed fixture checks the actual 200-token allowance (602 reads),
the exact minimum and one fewer, current and historical pins, the full
earlier request at **each** duplicate position, replay, revision, log
and work. All eight small cases fit. Both eight-holder controls refuse
under the ordinary ceiling. The two-request cancellation test exercises
the shorter walk at every cut (116, previously 247) and compares the
retry to a fresh ordinary edit. The count here measures polling, not a
change in the predicted distribution.

The per-edit read ceiling is cumulative across preflight, repoint and
wake. For R incident role links, F retained request fields and V unique
version checks the preflight reserves R + F + 3V values, plus the
current walk's scratch. F counts each decoded role, check, effect and
withdrawal, plus five values per saved request for ID, class, tick, last
holder and validity. The identity write and wake reserve the live IDs
and saved records alongside their own scratch. Read and scratch ceilings
are checked separately. These are bounds in logical values and charged
visits. They do not count allocator bytes or every machine instruction.
Ordinary slot prediction and settlement still require DB-75.

The release occurrence_space one-position control against 5cd4f92d
matched every occurrence checksum at 1,024, 4,096 and 16,384 tokens.
At 16,384, process peak RSS in one macOS run increased from 28,655,616
to 31,145,984 bytes. This is a storage tradeoff. No timing claim follows.

### Ordinary slot dependency visits (DB-75)

The static step reservation covers the Token population, Entity
population and distribution buffers. Slot prediction and settlement
now debit nested visits against the rest of that operator's original
limit. This includes reverse ownership checks on unexamined Tokens,
numbered heads (including misses), eligibility, versions and pins.
An exhausted check or cancellation fails the transaction. The same
meter applies to direct settlement. Additions across successful steps
contribute to StepCosts. An attempted step that rolls back cannot add
them. The new Rust cancellable push methods accept the caller's poll.

The first implementation charged a repeated raw scan of dependency
edges. It refused an existing 18-token span control. The final control
keeps its 56-read ceiling and original revision and retirement assertions.
For a fixed graph, group outgoing edge ordinals by type, retaining
insertion order and repetitions within each type. A consumer's ordered
dependency rows preserve relation priority. Membership in a revision
chain may be reused. Whether that consumer actually named the revision
must be checked separately. Invalidate temporary proofs on error.

Select each numbered source row once, including empty rows. Reserve
one source plus four values per outgoing edge for the class map and
ordered projection. Retain the winning ordinal and edge reference per class.
Walk takes that exact selection, refuses foreign and missing rows and
still ranks each assignment's witnesses separately. It uses a typed
slice for a single through relation. Rejected versions stay excluded
before recency scoring. A persistent outgoing ordinal index takes
additional memory proportional to edges. All temporary rows die with
the immutable read. There is no cross-revision cache.

Controls include differential index checks over 256 operations, a
duplicate on the same endpoint, discarded regions, graph replacement,
identical local IDs, peer pins, direct and scored one-short admission,
cancellation at early, middle and last polls, retry, cold replay and the
existing shared-target edit panel. The separate edit path now needs 40
fewer visits per measured edit. At eight holders restate costs 571,
redirect 648. Redirect still exceeds 602. No allowance changed.

Keep DB-75 open for review of the remaining bounds. Logical visits
and reserved scratch are not measurements of allocation bytes. The
rule's focus enumeration, the assignment product, ranking buffers and
retained support still use structural bounds. General chained binding
and independent metering of every operation remain separate work.

### Decoder acceptance and pivot register (B4.5)

The unconstrained reference at 345a495e accepts its fifteenth trial
at 1/16384 even when likelihood falls. With binary rows 1, 1, −1 and
initial weight 25 the trial loses more than the allowed slack. The
test decoder_last_damped_trial_matches_main_even_when_likelihood_falls
pins both weights and all callback fields to that revision. Cancellation
after acceptance keeps the accepted point. This records a historical
rule. Changing the objective or this rule would need separate review.

The pivot guard in #340 changed malformed-system behaviour. It uses
total comparison of absolute values and keeps the last maximum for
finite ties. Nonfinite inputs, zero or nonfinite pivots and nonfinite
solutions refuse the direction. A malformed Newton matrix also ends
the driver with Indefinite. No trial is installed on that failure.
The decoder exposes the retained point and iteration log. It does not
expose the driver's stop reason. Keep this distinct from a projected
stall, a cancelled update and an exhausted trial budget. See
a_pivot_must_leave_a_finite_solution and
malformed_or_nonfinite_newton_system_never_installs_a_trial.

### DB-74 follow-up, one identity history walk

Shared use proofs and direct wake checks read the same typed head,
owner, candidate and predecessor slices. An outgoing degree of zero
rules out a head without probing the index. Charge a lookup on an
indexed miss and each visited link on a hit. Validate every revision,
including the historical ones. Additional unrelated outgoing edges at a
mention and both revisions leave the visit sequence and choices exact.
An extra unqualified candidate on the old revision still refuses.

For the two edit directions at one holder the read charges are 244
and 307. At two, three, four and eight holders the observed charges
are 18n + 298 and 18n + 360. At eight this is 442 and 504, previously
571 and 648. All ten edits fit 602. All ten refuse at one short and
preserve requests, pins, transition history and accounting. The two
pending requests exercise 81 cancellation cuts, previously 116.
No change to production allowances. This result covers that panel,
not arbitrary fan-out or dependent wake chains. Retain the broader
cost and chain requirements. No inventory deduction.

### DB-75 follow-up, validated dependencies and replay limits

Metering exposed a regression in four of six historical documents.
For example, position 283 in the fourth document had 337 static
reads and 1,894 nested visits against a limit of 998. An unmetered
walk had hidden the work. Retain the same production limits.

The derived index belongs to the working graph. During settlement,
verify eligibility on newly allocated pinned Events
using the existing per-operator limits. This is additional work on
writes, charged in StepCosts. Abort on exhaustion or cancellation.
Reuse only a complete positive result. Keep the roots, all consulted
nodes and identity histories, including misses. Skip installation
inside a region or if any input already has an incoming version link.
Invalidate on an input attribute, dependency, owner, version link or
type remapping. This is conservative across unrelated proof groups.
It retains at most two membership sets over graph nodes and one
shared marker per interned type. No answer, rank or weight is stored.
A miss executes the ordinary check. The private marker separates
validation rules. Unrelated type additions preserve prior mappings.

The immutable walk expands a prepared source once per assignment.
Every witness still contributes in traversal order with the original
floating point grouping. Keep the exact head references from the paid
scan and the clocks read during version inspection. The through edge
still incurs a visit on expansion. Scratch includes the
retained rows and temporary continuations. A caller lowering the
step allowance must not prevent rollback of an earlier transition.
Rust Committed records now carry that allowance. The pending edit
and subsequent work retain the current limit. No checkpoint change.

Engine owns the index. Delete it when ordinary eligibility over the
authoritative graph meets the same bounds without retained proofs.
Verify invalidation, cold replay, cancellation, one-short refusal
and the six historical documents under their original allowances.
The index supplies no independent selection or retention policy.


#### Admission regression in #352 through #358

On the prefix sweep the pre-change graph admitted 296/296, #352
admitted 108 and 59249f7e admitted 200. On the four-span sweep the
latter admitted only 8/512 at limit 18. The first different holder
predicted the failed settlement at word 8, 12 or 16. Larger limits
hid all 504 refusals. The ordinary verifier re-read the just-written
consumer edges, rediscovered each pin and rechecked the same trigger.
After eliminating that work, repeated row expansion and clock reads
still left eight layouts at 58 visits against 56. Scoring can borrow
the original edges directly from the charged immutable projection.

Apply and verify under one exclusive graph borrow. Every identity
use of an identified mention emits its pin in the writer. On fresh
Events, accept that pairing only if every use was pinned, every other
source is a fresh unidentified Event and every pin has a single
revision in its history. Verify current state and recursively inspect
distinct sources, pins and candidates. Subscribe to owners, sources,
pins and all inspected dependencies before reuse. Other shapes require
the complete walk. Before installation, check incoming versions on
prior pins, or all inputs if the proof involved a nested history. New
pins and sources derive currency from the receipt. All inputs stay
subscribed to future revisions.

The [CI panels](../../crates/qlm-block/tests/cases/admission_matrix.rs)
require 296 admissions and 256 four-span orders in both scoring modes
at 18, 28 and 48 tokens. A further 2,720 tight layouts and 1,152 mixed
shapes cover shorter spans, repeated holders, intermediate reads and
minimum capacities. Compare ordered candidate IDs, weights, probabilities,
scores and replay with generous limits. On Apple Silicon the first two
panels pin 79df591e and the additional two pin independent main 0a69a436
digests. The intermediate de7939b1 restored the first two panels but
refused 132 tight and 260 mixed cases.

The settlement writer now shares validated histories and checks the
reverse incidence of each resident source once. A dependency from a
to b closes a cycle if b can reach a. Traverse backward from a, skipping
only replaced identity edges. New allocations have no old predecessors.
A 512-graph control compares the original forward test, including cycles
already present. Reachability scratch can still revisit the same frontier
for different sources. The receipt indexes owner assertions once, and
a protected two-edge revision has exactly one holder and one candidate.
Only that write transaction can reuse the observed candidate. Inspect it
after applying the writes. A superseded revision still fails currency.

A retained validation records at most one physical through-edge ordinal
per root. The graph derives it from its own typed index and invalidates it
even if removal of an unrelated edge could compact that row. A marker
cannot supply a destination. Negative zero, occurrence identity, cloning,
duplicate links and removal are tested. No model branch, ordering decision
or distribution is cached here.

For 7, 17, 27, 37 the ample final observation with read and scored push
fell from 168 charged reads at 59249f7e to 75, including 13 in the writer
and 8 in its subsequent proof. Historical chains rebuilt inside the proof
fell from six to zero and reverse slices from 24 to two. On the independent
ninth-token support fixture the read and settlement each cost 27. The
additional 12 visits pay for three distinct writer inputs and the reverse
cycle check. This changes reported work, without changing allowances.

An edit now projects only requested logical keys when possible. Equal
payloads retain their ordinal and epoch. Anchored and ambiguous requests
still require complete matching. At 48 holders the measured graph kind
lookups on a direct edit fell from 261,545 to 1,206, and on redirection
from 261,630 to 1,283. Charged edit reads remain 244 and 307 at one
holder and 298 + 18n and 360 + 18n at the tested sizes from two to 48.
At 16 holders redirection needs 648 and must refuse at 602. This is a
separate edit limit from the prefix admissions above. Counts of index
probes, visits, fields accessed, scratch values and process bytes are
different measurements. DB-75 stays open for edit and wake accounting,
large fan-out and end-to-end scaling. No whole-policy deduction here.

#### Same producer at two distribution placements

Main 0a69a436 and #351 606afe5a refuse the preserved format-2 migration
fixture df079e6c after #341. The immediate input of a row chain and a
later retained input may name the same distribution. Prove the producer
at both section validation and execution placement. Reject a different
source, any second output under the alias, a retained input visible inside
that chain, and a source across a vocabulary boundary. The five archived
responses use digest
`3a2791c64cc339b7235053c27d10f2477c65e0622bd9582f6a8cbe15c47bb5bd`.
No model-specific exception or checkpoint rewrite. Historical fitting
provenance still needs an explicit migration under DB-59.

#### Numeric observations after #342

The [consumer controls](../../crates/qlm-block/tests/cases/observation_integrity.rs)
follow the original observation across a sign, corrupt its key or
weight, verify atomic refusal and restore it before retrying. Separate
controls check preflight before any preparation and substitute a valid
recorded key without changing the words. Substituting zero, discarding
the key, ignoring a failed preflight and reconstructing the row key
from text each failed its corresponding test in an isolated export.
#### Holder edit resource correction (#349)

A clear of three supplied holders on 16 Tokens previously succeeded
with a two-read ceiling. The open-offer scan, old list and identity
resolution consumed work before admission. The edit now visits the
mention and identity history, all examined offer and supporting edges,
the position guard, old holders, proposed Token occurrences and their
candidate and pending rows. Pay for the simultaneous normalization
buffers and keep the old and proposed lists live during validation.
No graph mutation precedes the final successful reservation.

The sixteen-Token session control checks the original two-read failure,
cancellation, unchanged history and retry under ordinary limits. The
seven-entity control checks exact read and scratch admission, each
one short, and every cancellation cut. These are dependency limits.
General transition logging, graph writer validation and allocator bytes
remain separate. No limit increase or inventory deduction.

### Bounded undo for mention edits (DB-75)

A refused repoint can follow changes to a mention, its identity revisions
and several pending requests. On 186977db the enclosing session detected
the changed graph revision and rebuilt its entire committed history.
An instrumented release build counted the dependency visits inside
the ordinary writer between entry and return of `roll_back`.

The graph now retains inverse records while the existing typed writer
applies the identity change and wakes its dependent requests. A failed
edit restores both adjacency orders, overwritten attributes, type names,
validation proof and revision before control returns to the session.
Appending a new node or type needs only the original length and a debit.
The graph stays exclusively borrowed throughout. A successful edit still
logs the original transition and cold replay executes that request again.
Other transitions retain the session's reconstruction fallback.

The shared-target test in `tests/cases/slot_identity_sets.rs` checks
the following redirect cases. A short edit has a ceiling one below
the successful reservation total. The final reservation would take
eight reads and refuses before running. The writer column counts
dependency visits during that short attempt, before rollback.

| Holders | Exact reads | Short ceiling | Reserved | Writer visits | Base writer visits during rollback | New replay visits | Inverse changes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 307 | 306 | 299 | 113 | 3,072 | 0 | 85 |
| 4 | 432 | 431 | 424 | 116 | 6,640 | 0 | 85 |
| 8 | 504 | 503 | 496 | 120 | 14,608 | 0 | 85 |
| 12 | 576 | 575 | 568 | 124 | 27,184 | 0 | 85 |

For a same-target refusal the inverse has 54 changes at each size.
Both destinations admit at 602. The 12-holder redirect uses 160 undo
values at refusal and 187 at success. The journal and retained requests
together peak at 230 and 257 values respectively. The existing held
limit applies throughout. These are logical values. The size of old
attribute payloads, index movement, preflight collections and allocator
capacity still matter. Removing a relation rebuilds its source's outgoing
index once on undo. Restoring incoming ordinals can still shift multiple
entries per edge.

Run the shared-target test with `--features reconstruct-fault` to check
the replay counter in addition to graph allocation, historical pins,
transition count, revision, step costs, cancellation and cold equality.
The public Rust method `apply_graph_edit_observed` exposes the successful
reservations, writer visitor and inverse work even for refused repoints.
An early rejection before the transaction returns no measurement.
Its output lives with the caller and never feeds subsequent prediction.

DB-75 stays open. The writer visits are measured separately and remain
outside the cumulative read admission limit. Engine must remove redundant
walks, charge the residual visits and bound simultaneous planning scratch
while preserving admission and accurate refusal at unchanged ceilings.
This change removes a replay cost and retires no decision policy.

### Cumulative writer admission on mention edits (DB-75)

The comparison base is #362 at `e88af46d`. Its reversible writer exposed
dependency visits separately. The same visitor now reserves those reads
from the remaining edit allowance before accessing the graph, including
on attempts which roll back. `RepointWork.writer.nodes_read` is a subset
of `admitted_reads`. Consumers summing the two must stop doing so. The
committed step ledger still excludes an unsuccessful transaction. No model,
checkpoint, language decision or production allowance changes.

A wake already checks its trigger history. Keep that observation local
to the edit, discard it on a potentially overlapping write and check the
candidate set and endpoint eligibility afresh. A resolved owner and its
revision can supply the ordinary writer's pin for that same plan. An
event still requires its own classification, including the identity miss.
Invalidating a decoded request drops the payload once, retaining its id
and invalidation tag. Subsequent uses pay for a lookup and fresh decoding.
No eligibility result crosses a mutation.

For cycle admission, edges solely from fresh allocations to resident
destinations cannot close a cycle. For a single resident pair, inspect
the destination degree and relevant relation indexes before walking
predecessors. A self-loop fails before this test. A possible return path
still requires the normal reachability proof.

| 12-holder case | Parent admission | Parent separate writer | New admission | Included writer | Parent journal and retained peak | New peak |
|---|---:|---:|---:|---:|---:|---:|
| Same destination | 514 | 124 | 499 | 25 | 195 | 170 |
| Redirect | 576 | 142 | 553 | 25 | 257 | 225 |

The measured peaks count logical values in the transaction, including
retained requests. They do not bound allocator bytes. Keeping every
unwritten request decoded would reduce the redirect to 511 reads but
increase its peak to 348. The implementation keeps the parent retention
policy. The redirect now succeeds at 575 and fails atomically at 552.
The pinned-owner fixture admits at 71 reads and ten retained values,
including its five earlier reads. Test all smaller read allowances and
the original 73. The two-request cancellation sweep exercises 77 polls
instead of 81. Each request saves five history visits and gains three
event checks before the effect.

Run `cargo test --locked -p qlm-block --features reconstruct-fault --lib --test compose_sections`.
Check both directions, old and exact ceilings, one-short rollback,
unchanged historical pins, graph identity, cancellation, replay and
the four ordinary admission panels. DB-75 remains open for physical
work outside the dependency visitor, simultaneous planning scratch,
index movement, payload storage and log finalisation. Review these
separately before claiming a complete resource bound. No whole policy
has been retired.

### Pinned identity replacement and rollback (#362–364 follow-up)

An observed head can supply the first predecessor of an identity write. A read-only
pin stays borrowed. A replaced pin enters the same map as a walked head, so a
second replacement links to the first. Previously the writer consulted the map
during emission even when preflight had returned a borrowed pin without populating
it. An injected identity write in a binding plan lost its predecessor in this case.
The ordinary slot planner does not emit that combination.

A supplied Rust control adds the identity effect to the first of two requests.
Both arms start with the same relation vocabulary and the endpoint stays fixed.
The revised trigger has three revisions. Checking its history costs eleven reads.
Forcing the history proof to survive every write wrongly reduces the second
request from 36 reads to 25. A separate ordinary slot retirement control checks
that disjoint writes can keep the proof and retirement invalidates it.

The head map remains live during emission and now shares the held-value ceiling
with the growing undo journal. The two-replacement test checks a single map entry
at three values, exact capacity, rollback one value short, and retry. The map is
released before the next effect. DB-75 remains open for preflight collections,
index movement, payloads and finalisation. No production allowance changed.

A mutation revision belongs to the current branch of a transaction. Rollback
can reuse a discarded number. Discard any derived observations from that branch.
Debug builds compare the borrowed token order with the directed walk, including
a control that swaps equal-valued token occurrences behind the private handle.

### Invocation identity and retained computation

A program can be offered more than once. The offers can have different
names, domains, step and store limits, or contracts. The counted binding
policy can select just one of them. Resolving its proposal to the first
program with the same content ID could run the other offer instead.
Exhaustive binding could similarly lose a valid derivation.

The two binding policies now carry the selected offer through application.
A saved proposal requires the same offer even if the list was reordered.
The graph records the selected name for an acquired result. The scoring
hook and numeric read-back require that name and program together.
The supplied ALU set keeps its existing primitive identity.

| Identity | Scope and consumer |
| --- | --- |
| Canonical capability ID | Library, learned templates and program attribution. Existing bytes and normalization are unchanged. |
| Execution ID | Ordered program frames, constants and callees as actually supplied. A remembered checked call needs this as well as the contract and arguments. |
| Offer ID | Program and execution IDs, name, domain, work and store allowances and any checked contract. Used for live proposals and configurable numeric search reports. |
| Checked result evidence | Checked contract, ordered integer arguments and answer. The retained graph node separately carries provenance, revision dependencies, ordered operand occurrences and any derivation level. |

Checked execution validates a plan's entire correspondence with its
program before consulting remembered results. Even an unused constant
in a nested call can change frame size and the outcome under a finite
store limit. A hit charges logical steps and respects caller bounds.
A graph consumer instead uses an existing held value. It spends no
new executor steps and checks eligibility, current operands, domain,
contract evidence and result bounds. It does not reserve the resources
that a new call would need. A checked call cannot claim a result from
an unchecked one, even if both would have succeeded.

The working graph is trusted. Use the versioned graph edits. A receipt
does not authenticate arbitrary replacement of graph records. Existing
unchecked results still rely on the operand revision contract. Duplicate
eligible held witnesses that cannot be distinguished remain ambiguous.
Invalid declarations are refused before proposal scoring. This change
does not enable memory-reading capabilities.

**Migration.** Rust clients constructing a cycle `Proposal` for another
transform must set `offer: None`. Obtain invoke proposals from
`InvokeTransform::propose` and preserve their offer field. Numeric
derivation reports with configurable capabilities use
`qlm.quantity.derivations/2`. Compare them within the same report version.
Fixed ALU-only searches retain v1. Checked invocation writes a new
`invoke.checked.v1` attribute to working state. Reconstruct that state
from observations before expecting checked reuse. No persisted library,
checkpoint, template or contract format changes.

The [offer and retention tests](../../crates/qlm-block/tests/invoke_identity.rs),
[quantity report tests](../../crates/qlm-block/tests/quantity_graph.rs)
and [checked call tests](../../crates/qlm-program/tests/contract_exec.rs)
exercise these distinct consumers. Revalidation and hashing are host work
outside the executor step count. A future optimization needs immutable
validated plans and the same refusal and reuse results under changed
callers. No policy retirement is claimed. Engine owns the remaining
invocation boundary until shared enumeration preserves each policy's
support, spending, provenance and historical reuse on both paths.

Each new invocation result records its producing offer in
`invoke.producer.v1`. A later use can share an eligible value and still
have a different offer. Preserve `StepRecord.offer` and the ordered
`Chain.offers` and `Rejection.offers` when consuming traces or migrating
Rust struct literals. These fields describe uses. Reuse leaves the
producer intact. Both writers classify primitive provenance through
the same supplied-operation check. The raw graph writer remains trusted.

A direct application validates the offered body before execution.
The result limit also applies to fresh outputs that required no ALU
arithmetic, such as a copied operand. The
[witness controls](../../crates/qlm-block/tests/cases/invoke_witness.rs)
cover both boundaries and distinguish two offers of one shared result.

A shared node also cannot identify a scored parent. With two offers of
addition, three records (2, 3, 7) and a caller policy selecting the
first derivation of 5, retaining six first-level answers changed the
winner from 12 to 5. Live scoring used the last occurrence of a shared
node. Reading the Goal back selected the first. `StepRecord.application`
now identifies each successful application in cycle order. Keep this
ordinal when constructing a partial derivation. It is local to one run.

The Goal records only ambiguous operands in `candidate.parents.v1`.
[Its index](../../crates/qlm-block/src/quantity/graph/uses.rs) uses
one leading byte and 24 bytes per ambiguous operand before integer
storage overhead. The read verifies the child, slot and parent against
the ordered candidate and operand edges. Missing, trailing and malformed
entries refuse. Retention follows these uses independently. Creating
an Event per operand exceeded the original node allowance in the ordinary
reference replay control. This index adds no nodes or edges. Its memory
and lookup costs remain host work. They are bounded by the read's binary
operand count. The two invocation attributes participate in committed
Result reconstruction. The Goal index is derived during replay.

A program contract bounds individual arithmetic operations. A checked
move can transport and cache 17 under a three-bit arithmetic limit.
The block also bounds the answer exposed to a consumer and refuses
17 on that same offer. A result refusal on the last permitted step is
still a result refusal. Only explicit shared step exhaustion cuts off
the search. Otherwise a later zero-step reuse can still supply 5.

A nested checked call can exhaust its own `total_steps` while its
caller still has room. The block now checks both the typed limit
and the logical steps the caller spent. In the two-step projection
control a locally capped child stops after one step, two including a
parent call. The later affordable bindings must still run at the original
allowance. A tie with the caller's smaller allowance exhausts it.

Supply a fresh Goal to `derive_on_graph` for every read. A populated or
expired Goal refuses before scoring or writing. Appending another set
of weighted candidates to the same Goal could otherwise double total
mass and invalidate operand positions. The last holder's release
also replaces any parent index with an inactive marker. Earlier releases
keep the entire read available. Quantity records, committed results
and history are unaffected by index retirement.

The same ownership check applies to direct invocation writes. Appending
a second independently normalized set of candidate edges to a numeric
Goal could double its answer mass. Direct reads without writes still
work, as does chaining direct calls on a separate Goal. The
`direct_invocation_cannot_append_another_distribution_to_a_numeric_read`
control exercises both orders.
