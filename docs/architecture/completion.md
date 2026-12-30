# Architectural completion and the #322 inventory

**Can an acquired graph change the computation with the engine binary fixed?**
For a capability expressible in the supported primitives, adding it should require
a model change alone. Its learned relationships determine what to read, the next
operation, which result becomes a query, what must wait and when to stop. Rust
implements primitives, deterministic scheduling, validation, numerical contracts,
resource limits and atomicity. A graph node dispatching to a private predictor
fails this test.

This is a technical acceptance proposal against [c5381ab4](https://github.com/chrishayuk/qlm/commit/c5381ab4d195213547931a7df0f12a0ac64b50ed).
It records the independent Guardian classification and a separate Engine assessment
of implementation work. It grants no owner decision, retirement or training clearance.

## Three measurements

1. **Historical obligations.** Keep the [original ledger and exit tests](remediation-322.md).
   Of 43 entries, 11 have retired. B1.2, B1.7, B2.4, B3.2, B4.3, B4.4, B4.5, B5.2, B5.4, B5.5 and B5.8 keep their
   IDs. The open counts are 12 decisions, 7 mixtures, 4 copy and reuse, 3 fitting
   and 6 transitional entries, 32 in all. The [37-entry dependency panel](hidden-dependencies.md)
   still tests B1.2 and B5.2. Never remove their controls to align totals.
   B4.5 retired by deletion on 29 December 2026: nothing fits a constrained decoder, so its control has nothing to test.
   This page counted B2.4, B3.2, B4.4 and B5.5 as open until 30 December, although their mechanisms were deleted on 26
   and 27 December: the value fit, and the story memory corrections with their history indexes. The dependency panel
   had already dropped them.
2. **Semantics.** Guardian classified nine operations as necessary and 27 as
   distinct meanings that can share execution or require migration. Zero have
   evidence for unconditional deletion. A necessary operation can still have
   a defective implementation. Some of the 27 already share a kernel.
3. **Execution and violations.** Count independently callable producers or
   interpreters of a given result at a named boundary. Identify the state and
   control each owns. Count common code once across ledger IDs. Record which
   alternatives can bypass the graph, which are compatibility obligations and
   which remain unverified. Maintain open findings separately from route counts.
   Numerical methods, score units, parameter sets and unused test comparators
   do not by themselves establish independent execution.

## Graph infrastructure consolidation

Apply the [Knotrail boundary and migration tests](knotrail.md) when reviewing each execution boundary. Track the deleted structural implementation separately from any semantic retirement.

## Guardian classification by original ID

**Necessary** preserves the operation. **Share** preserves the distinction until
a common contract covers it or its callers migrate. The last column is Engine's
proposed convergence test. No present implementation is grandfathered.

| ID | Guardian | Meaning to preserve | Shared responsibility and test for completion |
| --- | --- | --- | --- |
| B1.1 | Share | Count backoff | Evidence lookup preserves a known prefix when the suffix is unseen. |
| B1.3 | Share | Exact memory strength | Selection distinguishes a probability gate from a signed log strength. |
| B1.4 | Share | Copy admission | Eligibility preserves a strict threshold, clipping and the open but empty offer. |
| B1.5 | Necessary | Causal predecessor addressing | Addressing preserves ties and no-read mass and refuses future routes even at zero weight. |
| B1.6 | Necessary | Competing derivations | Extension keeps operand order and separate witnesses when values coincide. |
| B1.8 | Necessary | Addressable executable candidates | Selection distinguishes scoring, binding and invocation for repeated and unseen IDs. |
| B1.9 | Share | Answers conditional on status | Evidence lookup withholds an offer when the required binding is missing. |
| B1.10 | Share | Ordered numeric features | Graph projections preserve separate value and Boolean keys and estimators. |
| B1.11 | Share | Reuse odds | Selection preserves complement transfer, clipping and protected outcomes. |
| B1.12 | Necessary | Selection of graph sources | Addressing preserves competing clauses before choosing words. Test link edits. |
| B1.13 | Share | Redistribution within a set | Probability composition keeps total member mass and leaves singletons fixed. |
| B1.14 | Share | Global contribution | Composition applies the conditional strength after local redistribution. |
| B2.1 | Share | Exact memory mixture | Preserve floor placement, units and zero and unit endpoints. |
| B2.2 | Share | Seen and unseen mask | Keep an empty open mask distinct from a closed gate. |
| B2.3 | Share | Spelling alternatives | Sum colliding outcomes and forbid word end at the empty prefix. |
| B2.4 | Share | Story adjustment | Retired by deletion, 27 December. |
| B2.5 | Share | Accumulated evidence | Preserve cleared terms, flooring and ordered log addition. |
| B2.6 | Share | Reuse mass allocation | Test transfer between a singleton and its complement separately from B1.13. |
| B2.7 | Necessary | Clause evidence links | Write B1.12 weights onto references. Check the vocabulary row passes through. |
| B2.8 | Share | Selected evidence | Preserve the dependency of the global offer on the local member row. |
| B3.1 | Share | Copy successors | Traverse occurrences once. Keep provenance, unknown exclusion and lexical match depth. |
| B3.2 | Share | Sentence reuse | Retired by deletion, 27 December. |
| B3.3 | Necessary | Directed relationship traversal | Follow independent destination edits and vetoes without losing paths or conflating suffix matches. |
| B3.4 | Share | Best run per form | Preserve structural spans, later ties and evidence from output-ineligible occurrences. |
| B3.5 | Necessary | Source and membership traversal | Retain competing sources and distinguish repeated members within a source. |
| B4.1 | Share | Golden-section optimisation | Use the common fitting lifecycle. Preserve objective call order and tie handling. |
| B4.2 | Share | Penalised bisection | Keep derivative signs, sparse cells, endpoints and cancellation distinct. |
| B4.4 | Share | Value optimisation | Retired by deletion, 26 December. |
| B4.6 | Necessary | Discrete structure search | Search executable graph choices with bounded trials, tie order, vetoes and cancellation. |
| B5.1 | Share | Numeric feature source | Replace the lexical alternative with declared graph observations. Preserve unknown, absent, zero and END. |
| B5.3 | Share | Open and closed numeric evidence | Use bounded provisional graph evidence and pending state. Never parse past a damaged closed mention. |
| B5.5 | Share | Story history indexes | Retired by deletion, 27 December. |
| B5.6 | Share | Sentence order and history | Invalidate on exported mutation. Compare live routes and cold reads under boundary and role edits. |
| B5.7 | Necessary | Reference lifetime | Keep references addressable past region disposal through two deferred consumers. Materialise on demand. |
| B5.9 | Share | Historical fitting meaning | Migrate explicit provenance without changing the source. Refuse missing declarations in the new contract. |
| B5.10 | Share | Rule and run formats | Compile both meanings to one relation executor. Preserve distinct effects and budgets at both lengths. |

## Execution baseline for the seven transitional entries

The unit here is a named boundary at which the engine can obtain the same kind
of result through different live mechanisms. Inspect both the caller and the
last consumer. A change of phase is a separate route only if it introduces a
different producer. A refusal or pending marker produces no substitute value.

| Boundary | Active production routes at c5381ab4 | What is independent | Exit evidence |
| --- | --- | --- | --- |
| [Numeric keys](../../crates/qlm-block/src/compose/numeric_step/bind.rs) · B5.1, B1.10 | 2 | Lexical keys and declared frame projections share statistical lookup. Boolean lookup can still request a separate lexical key. | Derive each query from the graph, including a missing-feature refusal and a separately addressed Boolean read. |
| [Numeric mentions](../../crates/qlm-block/src/compose/numeric_step/frame_state.rs) · B5.3 | 2 | Text parsing and graph mention lookup. A pending segment uses the parser before writing. | Provisional evidence survives edits and replay until closure. An invalid closed segment refuses. |
| [Occurrence execution](../../crates/qlm-block/src/occurrence/form.rs) · B5.10, B3.3, B3.4 | 2 | Rules and Reuse still invoke different interpreters. Their outputs are semantically distinct. | Execute both through shared relationships. Test the 64-token rule package and 4,096-token reuse configurations, including veto, redirection, ties and old limits. |
| [Copy provenance](https://github.com/chrishayuk/qlm/blob/0979580a/crates/qlm-block/src/sections/steps_copy.rs) · B5.9 | 2, now 1 | The old loader inferred the fitting meaning when it was left out. That loader is deleted. A saved copy step must state `fitted_under` (`saved/reads/steps.rs`), and one that is not a copy read's meaning (`qlm-block/copy-read/` and a number) is refused. It is provenance, not a version check: the step runs under the engine's own meaning, `COPY_READ_SEMANTICS`, whatever it says, and the session's evidence reports both as `fitted_under` and `runs_under`. | The exit is met by the code. Guardian has not reviewed the retirement, so the entry still counts as open. |
| Story history · B5.5 | Deleted by K-18 | Nothing read the count, order and last-sentence indexes. The Token nodes are the only history. | Edited stories equal fresh ones (`tests/story_edits.rs`). |
| [Sentence history](../../crates/qlm-block/src/token_graph/mod.rs) · B5.6 | Unverified | A position index can accelerate a graph read. The test-only array comparator supplies no production route. | Compare directed order after edits, invalidation, reconstruction and renumbering. |
| [Region disposal](../../crates/qlm-block/src/compose/steps.rs) · B5.7 | Lifetime test | Reference retention affects future reads. It is not an alternative producer. | Follow an ordinary produced reference through two wakes, rollback and cold reconstruction. |

This scoped baseline has **three runtime boundaries with two producers each**
and **one compatibility boundary with two interpretations**. The two index
audits and one lifetime test remain open. These are separate measurements.
They cannot be extrapolated into an engine-wide count. A boundary closes only
when the old producer is unreachable and its responsibilities have a verified
successor. A remaining split requires an explicit justification and test.
For each new boundary record the two call paths, model declaration, owner,
evidence and exit condition. Engine owns these migrations. Delivery verifies
them and Guardian independently reconciles the counts.

## Open findings and proof gaps

| Status | Finding | Evidence needed to close |
| --- | --- | --- |
| Demonstrated limitation | A fixed single occurrence read can preserve the input distinction while all its addresses miss it. | Pass the [addressing control](#addressing-expressiveness) through an acquired graph with the same executable. Preserve the historical negative control. |
| Demonstrated compatibility dependency | The format-2 DEL4 fixture `df079e6c` omits copy fitting provenance. Assigning the current meaning would misreport its history. | Verify a separate migration receipt, v1 fitting and v2 execution, original and derived digests, explicit refusals, cold replay and historical package access. |
| Demonstrated integrity defect on a supplied plan | A pinned identity replacement can lose its predecessor during emission. | [#366](https://github.com/chrishayuk/qlm/pull/366) must preserve revision links, invalidate affected proofs and refuse atomically at one value short. Recheck on main. |
| Incomplete resource accounting | DB-75 still lacks a complete bound for planning scratch, index movement, payloads and finalisation. | Instrument actual and charged work on success, refusal, cancellation, rollback and retry. Keep the admission panels and original allowances. |
| Unproved generality | Ordinary references across capabilities, chained deferred execution and learned control over language stage order remain unqualified. | Demonstrate graph-only changes to producer, dependency, wake, commitment, output and termination. Check irrelevant edits, restoration and cold reconstruction. |

This table tracks scoped findings alongside the [loss register](status.md#lost-identity-register).
It gives no clearance for other open losses. For instance, fast traversal in
[#367](https://github.com/chrishayuk/qlm/pull/367) removes work but leaves B3.1
and B3.4 separate. Removing lexical depth changed 16 of 256 edited copy rows.
Replacing structural depth changed 32 of 256 edited reuse rows. Both
substitutions preserved every intact row in the supplied panel.

## Copy provenance migration control

On c5381ab4 an isolated Rust probe used the public format reader and writer.
It supplied the historical fitting meaning recorded in DB-59 for DEL4 fixture
`df079e6c` and wrote a separate format-2 derivative `82140de6`. All 127 arrays
and the vocabulary matched by digest. All five [registered copy and spelling
responses](https://github.com/chrishayuk/qlm/blob/0979580a/tests/release/open_vocab.py) reported fitting under
`qlm-block/copy-read/1` and execution under `qlm-block/copy-read/2`. At the
same revision, 6,494,007 bytes matched after mapping only the new checkpoint
ID. Raw cold repeats matched within each identity. The probe refused a wrong
source ID, an existing declaration and an unknown meaning before publication.

This is a local fixture result. The production loader still infers absent
provenance. The original ID must remain reproducible, and an unknown historical
meaning needs explicit refusal. No B2Y rewrite or retirement credit.

## Addressing expressiveness

[MIGRATE-026 Rust control](../../crates/qlm-block/src/fit/occurrence_tests.rs)
uses one version-one occurrence read and a fixed count prior. Reproduce with
`cargo test --locked -p qlm-block --lib occurrence_v1_cannot`. It runs in the
ordinary workspace suite. The test constructs no acquired program and uses
no external model.

```text
B holds D . A holds B . F holds C . G holds H . final A holds
C holds D . A holds B . F holds C . G holds H . final A holds
```

Following subject relationships to a terminal value requires D in the first
case and B in the second. Both direct A questions yield B. The changed subject
cannot match any of the last eight query tokens or be a positive-offset
destination. All last-three-token conditions and vetoes agree. Every rule sees
the same source and destination positions, counts and destination words.
Changing rule weights, combining these rules or searching longer cannot supply
the missing distinction at this stage with this fixed prior.

Each of the 64 single-rule probes has different evidence but identical output
bits across the pair. There are 39 active addresses and 82 path witnesses per
story. Exposing a direct B query at address 9 changes the distribution and
finds two paths versus one. The B payload also reaches F. A supplied pivot
demonstrates sensitivity without demonstrating learned continuation.

Future positive qualification must keep the first differing graph occurrence
observable, obtain the next query from a previous result, distinguish subject
and payload roles, and follow a declared continuation or stop condition. Test
the direct query, role swap, irrelevant edit, missing relation, delayed binding,
loop refusal, restoration and cold replay. Freeze the binary and all unrelated
parameters. Report the first changed witness as well as the row. A larger
window may distinguish this pair. Use held-out lengths and permutations to
test the general claim. Preserve the version-one control when adding a more
expressive contract.

## Identity and expression acceptance

An occurrence, its lexical label, its role in one event, the participant
it denotes and the requested expression are independently addressable.
A participant can have several aliases and expressions. Resolution must
leave a usable reference for another checked invocation. Require the same
frozen model and executable to answer different requests over unchanged
knowledge. Keep the observed mention and the binding revision available
after expression, even when two labels have equal payloads.

For a supplied control, Red denotes Bill, Blue denotes Faith, and their
identifiers are K and M respectively. Red gives the key to Blue. Request the
alias, person and identifier independently for each role. Record the selected
event, occurrence, role, binding, next address, expression witness and
terminal reason before inspecting the answer. Predict the first difference
for each intervention.

| Change | Required result |
|---|---|
| Switch only the request | Same participant and knowledge. The supplier can yield Red, Bill or K. The recipient can yield Blue, Faith or M. |
| Rename Red consistently | Change the lexical witness and alias answer. Retain Bill and K. |
| Exchange the alias bindings | Preserve event roles and observed aliases. Exchange people and identifiers. |
| Exchange only the identifiers | Preserve the participant references. Only identifier answers switch. |
| Reverse delivery or change voice | Reversal exchanges participants by role. Equivalent voice changes can move occurrences while preserving participants. |
| Remove a required link | Expose the missing address or a declared refusal. Never substitute a direct alias-to-answer shortcut. Restore the link and check reactivation. |
| Supply alternatives or conflicting assertions | Distinguish zero eligible links, an explicit choice between viable referents and incompatible simultaneous assertions under a unique binding. Repeated support for the same referent need not conflict. Preserve witnesses and reasons. |
| Revise an earlier binding | Keep the historical answer inspectable. Recompute affected later uses, preserve unrelated uses and reverse the edit exactly. |

Repeat through ordinary checked execution with distractors, repeated labels,
different evidence order and a fresh process. Compare ordered receipts,
refusals, subsequent predictions and work at the original limits. A choice
permutation must not silently change the intended role or referent. Require
independent review of the complete panel before closing this obligation.

**Partial control.** Run `cargo test --locked -p qlm-block --test graph_calls expression::`.
The [session tests](../../crates/qlm-block/tests/graph_calls/expression.rs)
use existing programs with two supplied declarations. One expresses the
binding and one uses its occurrence to request a further expression. Both
receive identical observations. The tests compare fresh sessions and
replay, including an ineligible key and a successful retry. A consistent alias
rename preserves the requested endpoint. Breaking one end changes the first
pending occurrence before the final expression changes. Switching the two
bindings changes the downstream address. Changing only the expression value
leaves the short answer intact. Changing the declaration changes the
model. This leaves same-model request selection, natural language role
resolution, distinct conflict reasons and the full historical panel open.
A supplied uniqueness check outside the engine cannot discharge these
requirements. No new primitive or acquisition is authorised.

## Completion decision

A capability passes only when all the following are demonstrated together.

- **Model control.** Acquire a held-out composition using existing graph
  operations and the same engine. Persist, reload and invoke it without a new
  Rust branch, feature extractor, task-specific opcode or private state store.
  A supplied schedule proves configurability only. Report the source of each
  operation, dependency, address, eligibility rule and stopping condition.
- **Shared execution.** Address, Extend, Select, Commit and Retain operate
  over the same identities. Reusable primitives handle traversal, scoring,
  evidence, masking, mass allocation and regulation. Distinct numerical solvers
  share fitting admission, progress, cancellation, checkpoint and replay
  obligations. Explain any continuing separate executor and its exit.
- **Information preservation.** Maintain provenance, separate equal-valued
  occurrences, competing witnesses, historical versions and independent
  evidence and output eligibility. Materialise a reference on demand. A
  shared calculation must not collapse referents.
- **Causal authority.** Pass the [identity and expression controls](#identity-and-expression-acceptance). Rewire dependencies, substitute an intermediate, share
  work and remove required edges. Verify the predicted first change, downstream
  effects including END, explicit refusal or deferment, and absence of a hidden
  fallback. Shuffle storage order and restore the original graph.
- **Qualification.** Pass predictive, structural, computational, hidden
  dependency and resource checks under the original limits. Include cold
  replay, numerical order, admission, rollback and unrelated controls. Resolve
  material violations and unverified authority boundaries. Reconcile every
  surviving independent path with a tested reason. Require independent review,
  human approval and verification on integrated main.

No numeric inventory threshold substitutes for these tests. This register
does not authorise acquisition, model promotion or new execution machinery.
