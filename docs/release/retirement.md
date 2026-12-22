# Architectural exceptions for the consolidation review

Delivery reviewed the paths changed between 42a37bc8 and scratch tree bd02f14f9b6f89f33a0405c24f8932666502efae against the [Guardian count](https://github.com/chrishayuk/qlm/pull/324#issuecomment-7956642325). This is a proposed disposition for review. #322 remains open.

| Family | Stable | Main | Scratch, carried pending independent recount |
|---|---:|---:|---:|
| Decision policies | 10 | 14 | 14 |
| Fitting paths | 5 | 6 | 6 |
| Copy and reuse | 3 | 5 | 5 |
| Mixture policies | 5 | 8 | 8 |
| Transitional state paths | 8 | 10 | 10 |

Count each family separately. A single read can appear in several families. There is no total debt score. A change to a shared comparison, search loop or normalisation function needs separate evidence that the caller no longer makes the old decision. Require deletion of the superseded path, preserved behaviour outside the declared change and exact replay. Each row below assigns an owner and names the additional exit evidence. These are proposed exit tests for the remaining exceptions, without relaxing the [architecture register](../architecture/status.md).

## Decisions outside the shared selector

| Policies | Why tracked | Owner and exit |
|---|---|---|
| CountedGate, slot lambda, copy threshold, block route | Existing models encode distinct gates and cutoffs | Engine. Move equivalent admission and competition into Selection. Exercise equality, empty support, underflow, rejection and tie order. Remove dead parameters after explicit format handling. |
| Exact-memory gate | Fixed and fitted mixtures give different mass to exact evidence | Engine. Retain each model's declared link function as data. Eliminate independent arbitration and verify zero, unit and interior mass with the frozen fits. |
| TemplateScorer, Boolean AnswerTable, E3 AddressTable, capability address table | Operation, answer, operand and invocation decisions have different candidate identities | Engine. Use typed offers to the common decision with explicit support. Swap operands, answers and candidate allocations separately. Verify the selected use, limits and downstream dependency for each. |
| PyReadPolicy | Historical callback can supply an execution decision | Bindings and Engine. Remove the callback path after native session parity. Prove that enabling Python cannot change executable choices. |
| Reuse Branches, clause choice, selected redistribution, selected contribution | Source selection, within-set odds and global influence have different observables | Engine. Remove duplicate offer and arbitration rules where equivalent. Preserve witnesses across a repeated form, measure total eligible mass separately from odds and require a member-only swap to change the downstream use. |

## Other counted mechanisms

| Family and members | Why tracked | Owner and exit |
|---|---|---|
| Fitting — selected scalar maximum, cell derivative root, selected likelihood | The common interval update still serves distinct stopping rules. logsumexp is shared while fit scoring retains a separate objective. | Engine. Demonstrate common admission, convergence, failure and forward-score contracts. Compare one-step and terminal records, cancellation and all nine archived fits before retiring a site. |
| Fitting — value optimisation, decoder Newton, rule search | Continuous fitting and discrete search have different guarantees | Engine. Share bounded execution and accounting wherever equivalent. Show independent termination conditions that remain necessary with equal-budget traces and a refusal test for each. |
| Copy — R28, story copy, occurrence rules, occurrence reuse, clause plus selected | Each has a distinct statistic over the document. A derived cache cannot be directly addressed by the next operation. | Engine. Close DB-67 first using the original graph-write criterion. Inventory remaining callers, expose witness identity where applicable and remove duplicated traversals. Count policy retirement separately. |
| Mixtures — exact, mask, spelling, story correction, evidence | Different normalisation domains, order and zero handling | Engine. Use one evidence reduction per equivalent domain. Verify ordered terms, empty and extreme evidence, local edits and restoration on every caller. Keep a separate decision count when the policy survives. |
| Mixtures — reuse, clause, selected | Two-step mass, source weights and vocabulary competition differ | Engine. Compare terms before and after projection. Verify duplicate-edge refusal, independent equal values and unaffected odds. Retire a policy only when its independent normalisation or choice disappears. |
| Transition — E3 opt-in, text fallback, text number features | Legacy inputs may bypass graph identity | Engine. Remove fallback and test missing, ambiguous and revised operands through normal Rust sessions with no text recovery. |
| Transition — array read path, story arrays, sentence-session arrays, discarded distribution region, slot and spelling twins | Mirrored history or transient state can conceal a second authority | Engine. Reconstruct solely from the model, graph and logged transitions. Require causal edits, exact live versus cold comparisons, bounded caches and deletion of redundant stores. |
| Transition — copy-read/1 provenance and two occurrence codecs | Historical sections declare different semantics | Engine and Delivery. Freeze old packages. Verify explicit admission or typed refusal of old and unknown formats and remove bypasses only after compatibility evidence. |

## Further review before release

- Engine must account for the selected contribution variants separately in the information-loss review. The inherited ten-path basis does not settle whether these modes or new reference helpers introduce another transitional path.
- Inspect the graph traversal for protected dependencies, retained occurrence storage under DB-73 and temporary reductions under caller budgets. Require measured peak allocation and atomic rejection under insufficient limits.
- Delivery requires fresh ordinary demand and cold replay for LI-11. A usable supplied binding and a separately working deferred slot write cannot satisfy the joint gate. Keep raw mutation and legal session edits separate.
- The designated Guardian must verify the final source inventory on the integrated revision. This ledger grants no exemptions.
