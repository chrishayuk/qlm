# Engine inventory for the remediation review

This is the implementer's ledger for [Guardian's assessment of tree
1db62eb1](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7960854355).
The numbers identify the entries in its B1–B5 order. They count overlapping
behaviours, so adding the five totals would double count work. The review
baseline is 14 decisions, 8 mixtures, 5 copy mechanisms, 6 fitting paths and
10 transitional paths. Keep those totals for release decisions until an
independent recount. The [earlier recount](recount-322.md) distinguishes
policies from loop sites.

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
| Conditional likelihood change in this branch | `fit/selected.rs::likelihood`, inline word likelihood and its duplicate report in `fit/clauses/loss.rs` | `fit::native::credit::Conditional` scores one set of frozen offers. Test both offset conventions against previous expressions, including local credit, before frozen verification. |

Only the first row carries the engine deltas of #326, #327, #330 and #331.
It excludes the other teams' documentation, release oracles and research.
The earlier local combined tree is a comparison input only. The separate
occurrence, Python and class redistribution proposals are sibling changes.
This ledger gives no credit to an absent sibling on the current branch.

## B1. Decision policies

| ID | Source or decision | Disposition and evidence required |
|---|---|---|
| 1 | CountedGate | Fine and coarse hit counts with backoff. Compare unseen keys and remove the unused minimum only with a format decision (DB-19). |
| 2 | Slot lambda | Table overrides a smoothed rate. Share rate estimation with 1. Preserve overrides, missing conditions and zero support. |
| 3 | Exact mixture | Fixed log interpolation and probability gating have different units. Test floors and empty rows before deleting their separate policy dispatch. |
| 4 | Copy threshold | Clipped evidence governs whether to copy. Keep threshold equality and unknown forms in the parity controls. |
| 5 | Block route | Selects earlier nodes with residual mass for no read. Preserve positive-only top-k, ties and the plus-one denominator. |
| 6 | TemplateScorer | Scores derivations from checkpoint data. Require native session parity and addressable provenance for each alternative. |
| 7 | PyReadPolicy | Proposed removal in the Python branch. Delete registry, scorer callbacks and session injection. Require typed legacy refusal before mutation, native parity and independent stage checks. |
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
| 4 | Story correction | A class retains its total. The sibling class reduction preserves the old shifted-log arithmetic. Check decay, singleton and empty classes. |
| 5 | Evidence read | Clears selected outcomes and uses a running log-add total. Test input floors and extended rows bitwise. |
| 6 | Reuse | Gated mass for the set, then relative weights within it. Check untouched outcomes and empty complement. |
| 7 | Clause | A distribution over clauses. Inference writes links. Its old word redistribution survives in test-only comparisons. Keep graph and consumption controls separate. |
| 8 | Selected | Member redistribution then optional global evidence. Compare each intermediate row and the final probability. |

## B3. Copy and reuse

| ID | Source | What is still distinct |
|---|---|---|
| 1 | R28 | Consumes attached suffixes. Check repeated spans, equal forms with different followers and unknown surfaces. |
| 2 | Story | Depends on sentence history, repetition and admission. Test deletion and replay with origins before replacing memory. |
| 3 | Rules v2 | Follows relations under the short document limit. Retire only when a shared read passes the frozen relation cases at document length. |
| 4 | Reuse v3 | Picks a winning span per form with different boundary rules from 1. DB-67 requires the same stored witnesses and both outputs. Keep LI-10 open for lost alternatives. |
| 5 | Clause and selected | Membership and source competition precede pooling. Preserve distinct Token witnesses and the shared-form exclusion baseline. Changing that exclusion requires semantic review. |

## B4. Fitting

| ID | Source | Disposition |
|---|---|---|
| 1 | Golden section | Value-only evaluations. Shares the interval driver with 2. Test exact evaluation order and cancellation. |
| 2 | Bisection | Uses a signed derivative. Replacing it with 1 changes trials and fitted weights. Keep the two rules counted. |
| 3 | Selected likelihood | Proposed retirement in this branch. The native conditional objective serves both fitters and clause reporting. Check class mass added before the evidence, gradients and frozen records. |
| 4 | Value Newton and L-BFGS | Proposed retirement of independent iteration paths at 436885f8. Curvature and direction still differ. A strict recount must distinguish them from the solver driver. |
| 5 | Decoder Newton | A local solve remains in qlm-wgraph. Use a lower-level common contract without a dependency back into qlm-block. Test singularity, stopping and bounded refusal. |
| 6 | Occurrence search | Discrete rule exploration. Bounded trial enumeration and loss accounting need a shared contract. A continuous gradient cannot replace this search. |

## B5. Transitional state

| ID | Source | Required exit |
|---|---|---|
| 1 | E3 opt-in | Single graph source for the gate features, including a missing-feature refusal and intervention test. |
| 2 | ReadPath::Array | Retain the array reference only in independent tests after all live callers use budgeted token graphs. |
| 3 | Source::Text | Closed segments must have recorded mentions or explicit pending state. Open segments need bounded provisional evidence. Exercise budget, boundary and edit cases. |
| 4 | Single-word number test | Separate observed features from diagnostics of an unobserved target. Drive the former by graph evidence. Keep the latter out of prediction. |
| 5 | Story arrays | Recover sentence membership, origins and decayed evidence from edited graph state. Compare history rebuilds. |
| 6 | Sentence arrays | Replace positional state as an authority. Check both exact unedited parity and intervention dependence. |
| 7 | Discarded distribution region | Prove retained consumers can address needed state after the region closes, with no dangling endpoints or uncontrolled growth. |
| 8 | Standalone slot, spelling and value sessions | Collapse duplicate state transitions into ordinary session operations. Test partial words, repeated mentions and budget failure. |
| 9 | Copy-read/1 fallback | The missing provenance field denotes the historical fitting semantics. Do not rewrite old model data or silently assign the current meaning. Require explicit migration or refusal before removing the fallback. |
| 10 | Two occurrence forms | Same dependency as B3.3. A single section name does not retire a second interpreter. |

## Verification gates

Report predictions, graph state and operation traces independently. The
ordinary numeric fixture supplies the statistical token 4. The observed
control has the same token and no resolved use. A later goal consumes the
earlier Result in a candidate. This demonstrates neither autonomous
generation nor a winning acquired computation. Reconstruct from the
recorded Next and Push transitions in fresh processes. Keep the historical
unlogged-bind failure and original eight missed late writes visible.

DB-23 still requires bounded chained wakes, cancellation and metered
dependency work. DB-67 and DB-73 require cost and exact replay on the
graph relation. Keep the strict counts open until the independent audit,
including causal interventions and frozen checkpoints on the precise
candidate. The component checks cannot establish compatibility of the
combined tree.
