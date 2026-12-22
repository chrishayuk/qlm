# Verification map for the architecture register

The [architecture register](../architecture/status.md#debt-burndown-register) owns status and removal conditions. This map ties the [independent review](https://github.com/chrishayuk/qlm/issues/322#issuecomment-7960854355) of 1db62eb1 to executable checks. Source locations are relative to crates/qlm-block/src on that tree unless stated. Row IDs refer to status.md. A passing check alone cannot retire a row.

| Family | Stable | Main | Reviewed 1db62eb1 |
|---|---:|---:|---:|
| Decision policies | 10 | 14 | 14 |
| Fitting paths | 5 | 6 | 6 |
| Copy and reuse | 3 | 5 | 5 |
| Mixture policies | 5 | 8 | 8 |
| Transitional state paths | 8 | 10 | 10 |

Count each family separately. A single read can appear in several families. There is no total debt score. A change to a shared comparison, search loop or normalisation function needs separate evidence that the caller no longer makes the old decision. Require deletion of the superseded path, preserved behaviour outside the declared change and exact replay. Each row below assigns an owner and names the additional exit evidence. The stricter of the register and the release checks applies.

## Decisions outside the shared selector

| Policies | Why tracked | Owner and exit |
|---|---|---|
| CountedGate, slot lambda, copy threshold, block route (DB-5, DB-19). `counted_gate.rs:84, slots/read.rs:117, copy_read/params.rs:36, route.rs:44` | Existing models encode distinct gates and cutoffs | Engine. Delete caller gates and route all four decisions through shared Selection with checkpoint parameters. Exercise equality, empty support, underflow, rejection and tie order. Remove dead parameters after explicit format handling. |
| Exact-memory gate (DB-52). `mix.rs:65,97,131` | Fixed and fitted mixtures give different mass to exact evidence | Engine. Delete the private gate and encode the link function in the shared selector and verify zero, unit and interior mass with the frozen fits. |
| TemplateScorer, Boolean AnswerTable, E3 AddressTable, capability address table (DB-5, DB-14–17, LI-3–6). `quantity/scorer/mod.rs:147, compare.rs:205, compose/numeric_step/address.rs:43, capability_address/table.rs:29` | Operation, answer, operand and invocation decisions have different candidate identities | Engine. Delete private ranking and use typed offers to the common decision with explicit support. Swap operands, answers and candidate allocations separately. Verify the selected use, limits and downstream dependency for each. |
| PyReadPolicy (DB-71). `qlm-python/src/compose_numeric.rs:22` | Historical callback can supply an execution decision | Bindings and Engine. Remove the callback path after native session parity. Prove that enabling Python cannot change executable choices. |
| Reuse Branches, clause choice, selected redistribution, selected contribution (DB-68, DB-65). `cycle/selection/two_step.rs:59,79, clause_read/mod.rs:183, selected_read.rs:280, selected_read/contribution.rs:137` | Source selection, within-set odds and global influence have different observables | Engine. Remove caller-owned branch choice, clause arbitration and redistribution decisions. Preserve witnesses across a repeated form, measure total eligible mass separately from odds and require a member-only swap to change the downstream use. |

## Other counted mechanisms

| Family and members | Why tracked | Owner and exit |
|---|---|---|
| Fitting — selected scalar maximum, cell derivative root, selected likelihood (DB-61, DB-69). `fit/selected.rs:285,315, fit/selected/fitted.rs:109` | The common interval update still serves distinct stopping rules. logsumexp is shared while fit scoring retains a separate objective. | Engine. Demonstrate common admission, convergence, failure and forward-score contracts. Compare one-step and terminal records, cancellation and all nine archived fits before retiring a site. |
| Fitting — value optimisation, decoder Newton, rule search (DB-61, DB-69). `fit/values/row.rs:136,161, qlm-wgraph/src/decoder.rs:306, fit/occurrence.rs:105` | Continuous fitting and discrete search have different guarantees | Engine. Delete private iteration and admission drivers. Encode objective-specific stopping conditions under one bounded driver. Match equal-budget traces, rounding, limits and refusal for each. |
| Copy — R28, story copy, occurrence rules, occurrence reuse, clause plus selected (DB-41, DB-59, DB-67, LI-10). `copy_read/operator.rs:128, story/mod.rs:276, occurrence/mod.rs:285, occurrence/reuse.rs:154, selected_read.rs:280` | Each has a distinct statistic over the document. A derived cache cannot be directly addressed by the next operation. | Engine. Close DB-67 first using the original graph-write criterion. Inventory remaining callers, expose each contributing witness and delete independent match scans and winner policies. Count policy retirement separately. |
| Mixtures — exact, mask, spelling, story correction, evidence (DB-4, DB-52, DB-65). `exact/operator.rs:134, compose/evidence.rs:129, spell/kernel.rs:118, story/mod.rs:276, evidence_read/compute.rs:197` | Different normalisation domains, order and zero handling | Engine. Delete caller-local reducers and express domain, ordering and zero behaviour through shared evidence reduction. Verify ordered terms, empty and extreme evidence, local edits and restoration on every caller. Keep a separate decision count when the policy survives. |
| Mixtures — reuse, clause, selected (DB-65, DB-68). `occurrence/reuse.rs:470, clause_read/mod.rs:183, selected_read.rs:280` | Two-step mass, source weights and vocabulary competition differ | Engine. Compare terms before and after projection. Verify duplicate-edge refusal, independent equal values and unaffected odds. Retire a policy only when its independent normalisation or choice disappears. |
| Transition — E3 opt-in, text fallback, text number features (DB-10, DB-14–17, LI-3). `compose/numeric.rs:139, compose/numeric_step/frame_state.rs:311, compose/numeric_step/rows.rs:198` | Legacy inputs may bypass graph identity | Engine. Remove fallback and test missing, ambiguous and revised operands through normal Rust sessions with no text recovery. |
| Transition — array read path, story arrays, sentence-session arrays, discarded distribution region, slot and spelling twins (M1, M2, DB-6, DB-18). `token_graph/mod.rs:106, story/state.rs:65, session.rs:44, compose/steps.rs:653, slots/session.rs:22, spell/session.rs:42` | Mirrored history or transient state can conceal a second authority | Engine. Reconstruct solely from the model, graph and logged transitions. Require causal edits, exact live versus cold comparisons, bounded caches and deletion of redundant stores. |
| Transition — copy-read/1 provenance and two occurrence codecs (DB-41, DB-59). `sections/steps_copy.rs:115, occurrence/form.rs:31,35` | Historical sections declare different semantics | Engine and Delivery. Freeze old packages. Verify explicit admission or typed refusal of old and unknown formats and remove bypasses only after compatibility evidence. |

## Additional checks outside the five counts

Engine owns each implementation below. Delivery verifies it. The independent Guardian must confirm deletion and recount on the final merged revision.

| Register reference | Required proof |
|---|---|
| DB-5, DB-68 | Remove the private argmax at address.rs:193. Route through the common decision and compare winning witness, ties, empty input, typed refusal and undo. |
| DB-4 | Delete inline normalisation at slots/session.rs:233, fit/clauses/loss.rs:32, cycle/mod.rs:89 and invoke/enumerate.rs:166. Preserve finite guarding, reduction order, empty support and exact bits for each caller. |
| DB-67, DB-73 | Replace the derived index at qlm-wgraph/src/occurrence.rs:47 with graph-addressable matched stretches. Edit a single stretch, read its witnesses after cold replay and verify unrelated support. Charge resident and peak temporary bytes and traversal before allocation. Test one below each bound without mutation. |
| DB-66, DB-70 | Eliminate six bare-ID reads and duplicate registration across StepOperator, STAGES, NATIVE_READS and needed. Verify one declaration controls admission, execution order, costs and refusal. Test moved links, unknown and extended forms. Audit selected_read.rs:64 compatibility separately. |
| DB-23, LI-9 | Delete separate immediate and deferred dependency writers. Match pin sets across resolution orders and identify both repeated mentions. Retire pending markers after the last demand ends. Refuse undercharged traversal atomically. |
| LI-11 | Replace the unlogged fixture path in cycle/identity/reference.rs:56,115 with ordinary production and consumer demand. Remove independent field counters. Require identical live and cold pins, separate identity and value invalidation, consumed operands, costs and downstream effects. Prove label changes alone cannot alter validity. Four supplied binds failed replay in the preview. |
| DB-65, LI-11 | Reject duplicate edges without suppressing distinct equal-valued uses. Check repeated-ID subtotals, absolute eligible mass, odds, committed descendants and unaffected peers. |

Shared invocation operand features at invoke/step.rs:349 remove a duplicate calculation. The five strict counts show no net retirement on the reviewed preview. A lower count requires a site-by-site independent recount. Recheck all new paths for hidden state, including contribution compatibility and the three unclassified reference fields.

## Implementation changes under review

This comparison starts at the 1db62eb1 preview. Engine's isolated correction 43a1ec80b146ceb125193ef14338bb3aa960b467 includes that preview as a snapshot. Its ancestry cannot establish integration of the original PRs.

| Change | Evidence and outstanding work |
|---|---|
| U2 | The preview already shared invocation operand features in invoke/step.rs:349. The correction adds direct controls for constants, rejected inputs, repeated constants and rank. Count the original deletion once. |
| DB-4 | The four inline sites above now use the common reduction in cycle/selection/reduction.rs. Verify the all-masked sentinel and exact conditional-prior rounding. The callers still choose their evidence and mixture policies. |
| DB-68 | address::best and cycle::by_score now use cycle/selection/rank.rs. Check ordered ties, signed zero, partial selection and invalid inputs. Independent thresholds, gates and branch allocation still require removal. |
| LI-11 | WeightedPath stops summing equal-score routes to a shared endpoint. Unequal routes refuse. Require independent review of distinct qualified roles, partial traces on refusal, work limits and corrections to a shared suffix before accepting this semantic change. |

None of these changes establishes a reduction in the five independently counted families. Keep the preview counts until independent re-audit.

Delivery built this commit in a separate clean checkout. Binary SHA-256 `ec6db7b28fe2670d94b53e63a412efa927ac0abe350f9e894d892c6867a588ee`. The [release checks](../../tests/release/README.md) at 4572dc83 matched the 200 Native 1 and 800 COMPOSE-005 responses with exact cold repetition. All 320 story rows matched (file SHA-256 `46dc34d6d97e6373fa8707e5fad791dd2019986c980ba879de0911187b076bf2`). All five open-vocabulary probes matched the pinned digest. No fit, sealed evaluation or merged-main result is included. These probes do not exercise the changed multi-hop path semantics.

The follow-up 2ec4f067748867f168fcd33c83d784f8ee440b12 removed share_out, Branches::decide and distribute. Selection::redistribute now derives the partition from the input row. Its fixed and learned mass cases still make different choices. The bounded path trace is a separate semantic change. Require an independent count and graph review. Release binary `723b62ac62a73f9250ea60c6383b0fadc775783395176f6c07a87c297ff73931` repeated the same 320 story, 1,000 prediction and five open-vocabulary comparisons exactly, including the cold prediction and copy repetitions.

### Value optimisation (DB-69)

Delivery independently compared 2ec4f067 with 1480a576274692d11f8b5c1e1bfba14b0bb256a4. The latter deletes the row and joint value iteration loops. Use the same bench/compose/value_parity.rs from the latter commit with each isolated release build. Compile with `rustc --edition 2021 -O`, supplying each build's `-L dependency=target/release/deps --extern qlm_block=target/release/libqlm_block.rlib`. Run each with RAYON_NUM_THREADS=2. Compare complete output bytes, including counters and stops.

Both produced 35 rows and 164,777 bytes with SHA-256 `788a34f88d9f87b0d1c5c99fa8b0034bc741af2cec39592b0bb63197cfcb76c7`. This supports retiring a separate driver. Objective-specific termination remains. The proposed fitting count of five requires independent audit and exact frozen refit coverage. These synthetic solver controls cannot provide either.

### Reference state (LI-11)

272bd004 removes the unlogged helper writes and per-field counters. The [reference check](preflight.md) covers ordinary numeric replay and supplied commitment protection. Verify revision authority for each new consumer, payload correction under stable identity, bounds and deferred consumption separately before closing LI-11.

## Retirement queue after the physical filter correction

This section uses the [Engine inventory at 7dbc9f35](https://github.com/chrishayuk/qlm/blob/7dbc9f358deeadba44d9fbe9b0eff4d249be55f4/docs/architecture/remediation-322.md).
Keep the independent count of eight mixtures, five copy mechanisms and ten
transitional paths until Guardian checks the deletion diff. The other proposed
reductions are B1.7 and B4.3/4. Faster scans, fewer allocations and successful
budget checks have no effect on these counts.

Engine owns each production change. Delivery checks the parent and candidate
with the [fixed retirement fixtures](../../tests/release/retirement/README.md),
frozen panels and caller audit. Maths independently checks computational
effects. Relationship Research checks whether references and provenance
survive the proposed replacement. Guardian reviews each proposed count against
the same head. Keep the source diff and outcome comparison together.

| Priority | Entries | Production decision to remove | Evidence needed beyond a deletion diff |
|---|---|---|---|
| First | B2.6 and B2.8 | Reuse partitions in `occurrence/reuse.rs`, then `Reuse::combine` supplies odds to a second partition. `SelectedRead::redistribute` constructs its own fixed-mass proposal. `fit/reuse/loss.rs` splits gate probability again. | One decision on the input row serves both consumers and fixed-weight scoring. Compare protected outcomes, empty sets, damped and extreme odds, shared-form witnesses, redistribution and optional global influence separately. Inspect the caller after inlining or renaming. Count any independent choice still made there. |
| Next | B5.4 | The observed K feature invokes the single-word parser at `compose/numeric_step/features.rs:30` before `address_lams_of` obtains the gate weight. | Use one graph observation for the recorded key and the actual read. Change only a relevant relationship, inspect the key and weight, restore and replay. Cover an open segment, a number in a phrase, spelled input and END. Keep unobserved target diagnostics in `compose/session/invoke_rows.rs` isolated from prediction. |
| Copy | B3.3 and B5.10 | `occurrence/form.rs::operator` still chooses separate Rules and Reuse interpreters. The old Rules path follows editable links and the Reuse path follows lexical occurrences. | One ordinary graph executor passes the frozen WRRU relationship cases at document length. Verify the 64-token Workbench Rules v1 package and the 4,096-token Reuse v3 panel independently. Remove the separate search and mask. Refusing every Rules package or merely unifying the codec fails this exit. |
| Copy | B3.1 and B3.4 | R28 and Reuse still decide candidate admission, boundary handling and scoring separately after the graph match. | With equal-length repeated spans, inspect both follower IDs before projection and the chosen witness afterwards. Repeat with detached forms, END, missing origin and open vocabulary. Removing the array API alone earns no count change. |
| Mixture | B2.1, B2.2 and B2.5 | Exact, mask and evidence retain distinct rules about floors, eligible outcomes and total mass. | Show a single admission decision, compare cleared and protected outcomes, and preserve running versus shifted arithmetic where results differ. |
| Mixture | B2.3, B2.4 and B2.7 | Spelling collisions, story classes and clause links have different output domains. | Demonstrate whether the same operation can handle each declared constraint. Inspect colliding spellings, retained class mass and consumed clause links. Never discard path identity to reduce a count. |
| Copy | B3.2 and B3.5 | Sentence repetition and clause membership still compute support independently. | Keep sentence origin, directed member evidence and equal-valued occurrences editable through subsequent use. Check LI-10 to LI-12 separately. |
| Transition | B5.1 and B5.3 | Optional E3 admission and text-derived open or truncated segments remain distinct from the K feature. | Check missing keys, pending segments, closure, truncation and repoints. A K change alone cannot retire either entry. |
| Transition | B5.2, B5.5 and B5.6 | Block and story sessions and the Python argument parser still expose array state. | Migrate public callers, training inputs and sentence history to bounded graph reads with edit and reconstruction controls. |
| Transition | B5.7 and B5.8 | Temporary distribution state and standalone sessions can own separate transitions. | Verify downstream references survive region discard. Compare ordinary and standalone partial spelling, slots and numeric continuation at every refusal boundary. |
| Transition | B5.9 | The section reader infers historical fitting provenance for missing metadata. | Keep the historical package immutable. Demonstrate explicit migration or typed refusal and verify `df079e6c` with its frozen engine. Never relabel old fitting semantics as current execution. |

### Baseline limits

The mixture tests fix weights and evaluate probabilities and local derivatives.
They do not optimise or qualify a model. The K test exercises the actual session
gate, whereas `every_family_keys_from_the_graph` constructs a Features value
directly. Both can pass while text still supplies the observed kind. The run
fixture finds two distinct followers even when the projected word and both
lengths agree. The current read selects the later witness in those cases.
Changing that observable needs a declared semantic review.

Keep DB-23 admission and chaining and LI-12 destination provenance open on
their own evidence. Independently audit the integrated tree before reporting
any release reduction.
