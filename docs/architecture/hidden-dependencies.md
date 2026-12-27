# Hidden computational dependencies

A table can stop selecting answers and still decide when an answer ends.
Before deleting a mechanism, find its last reader and reproduce every surviving
effect. Apply the [Guardian review](guardian.md#hidden-computational-dependencies)
to the combined revision, including its checkpoint boundary.

## Numeric result

The original checkpoint encodes two uses of the value prior. The graph address
replaces the word estimator for selection. The prior still belongs to END.
For positive `post_n` the shared primary estimate takes `post_n` hits in
`post_n` trials with the original `a,b`. Zero disables this mixture. This
coefficient and the final probability assigned to END are different quantities.

With the supplied identity class map and `post_n = 2`, removing historical
counts left the observed distributions unchanged. Changing only the old
`b` from 3 to 15 lowered END probability after the answer from about 0.444
to 0.156. Increasing `a` raised it. Neither intervention changed preceding
rows or the active address weights. With `post_n = 0` neither moved the rows.
Changing the active class for “answer” did move the offer. Word fallback still
requires the original counts. The estimator's `min_lam` contributes to identity.
The read configuration's `min_lam` actually controls admission.

The [composition binding](../../crates/qlm-block/src/compose/numeric_step/bind.rs)
now converts the prior into an END coefficient once. The document and its
reconstruction share that binding. Only the active value estimator is reachable
from the step. A missing graph Boolean table still selects the declared word
Boolean estimator. The checkpoint retains its original data for round trips and
an explicit address change. No format or hash migration is implied.

The trace previously recomputed the word weight at settlement. On the test-only
graph edit, changing the recorded observation to 0.625 left the trace at
0.8901515151515151. Both address modes now report the observation. An offer
without a valid weight or a required trace key is an error. A recorded zero is
valid. With a graph Boolean table, the observed Boolean weight is also
required and must lie in [0, 1], even when no status has an answer.
A sign continuation carries the original offer without a new graph weight. Before the first word
there is no Token to carry a read.

The architectural element is selection over a working Token and its Goal.
The existing address, derivation executor, primary estimate and value kernel
supply it. This change adds no learner, persistent state, specialised operation
or capability dispatch. The weight and END checks apply to arbitrary numeric
offers. Engine owns the remaining compatibility dependency. Removing the old
word table from checkpoint data requires an explicit source for the END prior,
a versioned migration of identity and an answer for models that switch back to
word addressing.

## Reading the intervention panel

The [reference observations](hidden-dependencies.tsv) come from the Rust tests
overlaid on `86c05313`. Each of 210 named probes runs three independent arms
from the same baseline. The 39 identifiers overlap. A probe shared by several
entries counts once. A field tested in more than one mode counts once per mode.
Since 27 December 2026 the register holds 197 probes and 35 identifiers: B4.4's
eight probes went with the value fit they probed (26 December), and the five story
coefficient probes shared by B2.4, B3.2 and B5.5 went with the story memory corrections.
This is a supplied fixture audit. It cannot establish population coverage,
capability acquisition, or the absence of other consumers.

The [test helper](../../crates/qlm-block/tests/dependencies/panel.rs) rebuilds
each arm twice and restores the baseline after each arm. It hashes length-framed
intermediate and downstream observations in baseline and arm order, preserving
binary64 bits. Errors have a separate tag and their full message. The three
columns follow the values in the Rust test. Optional fields can be removed.
A zeroed vector, a neutral scalar or an invalid required value exercises a
different contract. For a series, the arms zero the field, perturb cell zero,
then substitute a fixed same-shape series. Some categorical and bounded fields
have only controls or alternative settings. A refusal can be an expected budget
or validation outcome. The helper compares the visible outcomes, including
refusals. Only tests that inspect state on failure establish atomicity.

| Observation | Meaning |
|---|---|
| both | Both recorded outputs changed |
| intermediate | Only the first changed, for example fitting provenance or solver events |
| downstream | Only the second changed, for example the distribution after a gate |
| same | Both observations matched on this fixture |
| refused | No complete output pair was available |

The first observation can be a control, such as the other status in the answer
table, or an observed score alongside the full row. Downstream includes weights,
winning indices and policy records in component tests. Counting all such changes
as changed language predictions would overstate the result.

## Inventory and remaining tests

The numbering follows [issue 322](remediation-322.md). Each row names the
inputs under review, the observed boundary and work that remains before
retirement. Where the last column names a field, its independent effect remains
open even if other fields in the same structure are covered. Engine owns these
open tests. Guardian independently determines retirement.

| Entry | Inputs and consumers | Remaining exit evidence |
|---|---|---|
| B1.1 | Fine keys, totals, hits, width, coarse prefix, a, b, s and minimum → value weight and END | Unknown symbols, padding and identity migration |
| B1.2 | Slot n, hit, fitted weight, a, b and post_k → offer and post row. Read and held limits → binding wake | Context, class support, beta, post counts and chained wake under edits |
| B1.3 | k_base, w, floor and prefix → exact mixture | Probability variant, equality and empty support across both units |
| B1.4 | Copy gate, feature mean and scale, logit clip, threshold → application | Threshold equality and origin substitutions at unknown forms |
| B1.5 | Self, START, window, selection, top-k and temperature → route and full row | Damped residual, tie order, address tables and head-specific routing |
| B1.6 | Template theta, dense terms, word vectors and classes → derivation scores and mass | Template substitutions, hash buckets, earlier results and held-out invocations |
| B1.8 | Training records, smoothing and feature families → capability scores and winner | Candidate order, unseen ids and downstream execution under limits |
| B1.9 | Status counts and smoothing → answer distribution with other-status control | Comparison rows, content mask, dimension, threshold and missing bindings |
| B1.10 | Feature order, classes and active count priors → offer and row | R, P and Q bin edges, K classes and the Boolean estimator independently |
| B1.11 | Native odds and longest-run weights and scales → reuse group mass | Remaining gate inputs, clipping, protection and empty sets |
| B1.12 | Clause evidence weight and scale → selected graph links and prediction | Cuts, common form mask, all evidence families and correction replay |
| B1.13 | Member weight and scale → local redistribution before contribution | Per-member substitutions and exact mass outside the set |
| B1.14 | Missing, zero and changed additive strength → final row | Conditional codes, predicates, limits, table and linear coefficients |
| B2.1 | Exact interpolation and prefix → composed rows | Memory order, discount, token counts and memory floor independently |
| B2.2 | Eligibility mask, g_new, g_old, segment boundary → observed scores and rows | Recent-word filter and attestation after repeated edits |
| B2.3 | Spelling lam, half, beta and max_len → repeated word, character and END rows | Alphabet, fallback, n-gram counts, collision and partial-word correction |
| B2.4 | Retired on 27 December 2026 with the story memory corrections (score_story, DB-83). Its five probes left the register (they were shared with B3.2 and B5.5) | None: the mechanism is gone |
| B2.5 | Vectors, bias, recency, count, gate, state, match, context, topic, fades, scales, projections, trust, floor, window and clearing → evidence and row | Bucket edges, mode map, selected columns, row names, END and dimensions |
| B2.6 | Gate and path coefficients → reused words and complement | Empty complement, rarity and complete witness edits |
| B2.7 | Clause scale and coefficient → member weights and pooled row | Compare links before pooling under all boundary edits |
| B2.8 | Local member and global additive strengths → intermediate and settled rows | Fitted cells over the same observed offers |
| B3.1 | Mean, projection, address, sources, rates, clips, floors, tiny and gate → running evidence, copy weights and row | State and address dimensions, row names, unknown id, maximum length and witness multiplicity |
| B3.2 | Retired on 27 December 2026 with the story memory corrections (score_story, DB-83). Its five probes left the register (shared with B2.4 and B5.5) | None: the mechanism is gone |
| B3.3 | Rule address, weight and veto → path evidence and final row | Rule removal, activation and destination edits at the document bound |
| B3.4 | Run limit, copy length, boundary and shifted control coefficients → gate inputs and row | Exercise crossing winners, all recency, count, rarity, distance and base terms |
| B3.5 | Clause and selected member coefficients → eligible words and distribution | Overlapping membership, competing sources and shared-form exclusion |
| B4.1 | Golden section upper bound, iterations, objective and cancellation → trial sequence and estimate | Fit-specific endpoints, ties and tolerance |
| B4.2 | Bisection upper bound, iterations, slope and cancellation → trial sequence and estimate | Flat endpoints and fitted cell minima |
| B4.4 | Retired on 26 December 2026 with the value fit it probed (Newton and L-BFGS over value tables). Its eight probes left the frozen register, which then held 38 identifiers, 202 probes and 606 arms | None: the mechanism is gone |
| B4.5 | Initial weight, iterations, tolerances, penalty, chunk and cancellation → decoder trajectory and weights | Forced acceptance, pivots and reduction order with wider inputs |
| B4.6 | Document, token, path, trial, rule, position and symbol limits → trial costs and winner | Change the population, prior, description costs and tie order independently |
| B5.1 | Address omission, family reversal and substitution → recorded weights, rows and END | Irrelevant and missing features on non-identity maps |
| B5.2 | Route switches applied to array and graph sessions → exact readout and row parity | Prove graph-only causal dependence before removing the array reference |
| B5.3 | Lexical limit and frame window → quantities, offers and predictions | Open segment, label, separator, scaling, question, correction and text fallback |
| B5.5 | Retired on 27 December 2026 with the story memory corrections (score_story, DB-83). Its five probes left the register (shared with B2.4 and B3.2) | None: the mechanism is gone |
| B5.6 | Candidate window and weighting → graph versus array token state | Sentence boundaries, roles and edited first-pass state |
| B5.7 | Stage removal and order, supplied rare likelihood → rows and surviving witnesses through END | Exercise retained consumers after region disposal and chained production deferral |
| B5.9 | Absent, malformed and substituted fitted_under → decoded provenance, operator identity and copy outputs | Versioned migration including old checkpoint writer and loader |
| B5.10 | Version 1 rules and version 3 run inputs → separate path and output observations | Same witness population across both interpreters and short versus long budgets |

## Reproduction

Run from the checkout root. Keep compiler, target, profile, numerical libraries
and reduction order fixed. The captured reference used Apple Silicon and test
optimisation level 1 for qlm-block and qlm-wgraph. The comparison script reads
only the Rust test output. The macOS Rust workflow repeats the filtered
comparison in release mode and checks the parser against malformed logs.
A platform discrepancy requires investigation before changing any digest.

```sh
perl -e 'alarm 1800; exec @ARGV' cargo \
  --config 'profile.test.package.qlm-block.opt-level=1' \
  --config 'profile.test.package.qlm-wgraph.opt-level=1' \
  test --locked -p qlm-block --lib --test address_gate --test compose \
  --test capability_address --test copy_read --test deferred_session \
  --test evidence_read --test graph_reads --test quantity_contracts \
  --test quantity_scorer --test story_session --test decoder \
  -- --show-output --test-threads=1 dependency_ supplied_veto_and_surviving \
  >target/dependencies.log 2>&1 &&
perl -e 'alarm 30; exec @ARGV' python3 -B scripts/architecture/dependencies.py target/dependencies.log
```

For a new platform, run the same command on the test-only revision
`6f4d66fe` (the parent engine plus the probes) and keep its Rust output.
Pass `--base-log PATH` to the candidate comparison. The separate
settlement fault test intentionally fails on the parent. The filter above
excludes it. The fixture hashes do not replace a frozen model evaluation,
a logged graph intervention or independent Guardian review.

## First comparison

At `9b262bca` all 210 digests matched the parent across all 630 arms.
342 arms changed both observations, 59 changed only the downstream observation,
five changed only the intermediate observation, 136 matched and 88 refused.
These counts compare each arm to its own intact run. The five intermediate-only
effects involved capability smoothing, copy clipping, decoder KKT tolerance and
two copy provenance cases. The panel does not test each cell of every table or
all reachability conditions. The strict count remains 13/8/5/5/8 pending review.

## Following up unchanged observations

The original three-arm fixtures stay fixed. Of 136 unchanged arms, 36
belong to probes with an observed effect in another arm. A further 31
share a probe with a refusal and no effect. The other 69 belong to 23
probes unchanged in all three arms. These probes include explicit
overrides, identity fields, resource limits and statistical parameters.

Two additional controls expose effects in eight of those 23 probe
contexts. They run outside the 630-arm register.

- [Reuse](../../crates/qlm-block/src/occurrence/reuse_tests.rs),
  `crossing_and_shifted_crossing_choose_opposite_followers`. The original
  document leaves both crossing weights inactive. In `0 END 1 0 END`,
  the matching suffix precedes 1. Increasing its crossing weight favours
  1. Increasing the shifted crossing weight favours 0 instead. Zeroing
  each weight reverses its effect. All six edits preserve the gate and
  every other outcome. Each control restores exactly.
- [Numeric](../../crates/qlm-block/tests/dependencies/numeric.rs),
  `beam_needs_a_second_level_and_window_needs_an_unlabelled_frame`.
  The driver truncates the parents used by the next level. A one-level
  search has no such consumer. With three operands, changing the beam
  from 20 to zero changes the answer row at depth two for both address
  sources. A question label and separator determine frame start when
  present. Removing the label and separator exposes the effect of the
  window for both address sources with END evidence enabled and disabled.
  Every comparison changes one setting on the same input.

These tests exercise the existing prediction paths. They do not add
training data or change checkpoint semantics. The remaining 15 quiet
contexts are the slot override (1), inactive word counts (2), disabled
END priors (2), estimator minimums (6), the word key under graph
addressing (1), and fitting resource settings (3). Check identity,
switching, refusal and cost before considering any of these removable.

## Fifteen contexts that survived the first follow-up

A quiet result depends on what is observed. The next probes also inspect
the live decision ID, reconstructed evidence, solver work and reduction
order. Keep these paired controls separate from the original 630 arms.

| Original field or group | Contexts | What makes a difference | Consequence |
|---|---:|---|---|
| Slot `masked_hits` | 1 | Remove the fitted rate and the same hit substitutions change the estimate and final row. Restoring a fitted zero or positive override masks the changes again. | Keep counts for explicit fallback. |
| Graph mode, historical counts | 2 | With END off or on, removing counts has no effect until the address declaration is withdrawn. Then the two word estimators predict different rows. | Drop the inactive estimator from live graph reads. Retain switchable checkpoint data. |
| Graph mode, historical priors | 2 | Change either prior after removing all counts. With zero `post_n` the identity changes. With positive `post_n` the END mass also moves in the predicted direction. | Preserve the explicit termination coefficient bound at composition time. |
| Word, graph and shadow `min_lam`, END off and on | 6 | Every change moves the operator ID on otherwise identical rows. Raising the step threshold suppresses the offer independently. | Only the step threshold controls admission. Removing the estimator field requires a versioned identity and checkpoint decision. |
| Graph mode, question prefix width | 1 | With class addressing the step ID changes and the row is identical. Returning to a two-column word estimator refuses the three-component key. | Preserve width and padding. Never truncate the prefix to avoid refusal. |
| Decoder `chunk` | 1 | Gradients of 2^54, 1, −2^54, 1 sum to 1 in order and 0 in pairs. The one-step fits differ. Restoring the original grouping restores the weight. | Chunk boundaries affect numerical replay. Changing worker count must preserve the specified grouping. |

Run the Rust tests from this revision.

```sh
cargo test --locked -p qlm-block --lib dependency_slot
cargo test --locked -p qlm-block --test address_gate context::
cargo test --locked -p qlm-block --test decoder -- decoder_chunk
```

None of these probes certifies an unused parameter. A decision ID names
an operator under its existing contract. It does not by itself identify
all model payloads. For example, keep the checkpoint identity alongside
it when comparing different sets of counts. The controls use supplied
models and do not establish learned ordering.

### Ordered reductions at the review boundary

A literal log mode used to escape the probability guard without entering
any other check. The syntax check now requires these live expressions,
their enclosing functions and their multiplicity in addition to the
single mass call. The removals-only site ledger does not change.

| Caller | Reduction | Distinction to preserve |
|---|---|---|
| Evidence read | Running log score | Cleared outcomes, floor, running total and scaled base |
| Mask evidence | Log score | An open empty mask normalises the parent |
| Exact log interpolation | Log score | Two coefficients and the evidence recording hook |
| Selected contribution | Log score | Empty or zero evidence leaves the parent alone |

A second call, reassignment of a mode or movement to another function
requires explicit review. A syntax check cannot prove that the input
row came from the intended graph relationships. Keep the causal and
replay controls. This change retires no mixture policy.

### Counted queries at the numeric boundary (B1.10 and B5.1)

The word gate and class address now describe inputs to one lookup.
A word key takes the previous two surfaces and the declared question
prefix. Keep missing components, a short prefix and an unknown word
distinct. A declared address reads the ordered families on the frame.
Value and Boolean tables can consume the same projection. Each encodes
it in its own symbol pool. Without a declared second table, comparison
keeps its own word query. Selection still uses the original estimator,
smoothing, minimum and offer order.

AddressTable::row, key and key_of_row now return Result. Propagate
failures. Check family names, bins, vocabulary and gate widths on
admission, even after a public field was edited. A recorded start needs
the declared row and all expected masses, including zero. A transferred
sign needs a single Goal and its posterior. Refuse a partial observation
before estimation. The address_gate tests edit just the directed order,
remove part of an observation, rewire a transfer and supply invalid
model declarations. The stored mass is an observation, never recomputed
from an edited key.

This removes separate lookup code. It preserves two possible sources
of key components, conditional comparison, transfer and provisional
frames. Keep the decision count unchanged. Full retirement needs a
single declared source for each feature and graph provenance through
observation, refusal and replay. No learning or checkpoint rewrite.

At the same boundary, refuse a count-bin edge that would change on
conversion to the graph's dense number. A mass must occupy exactly
one column. A start link carries unit weight. A transfer link carries
the posterior and an explicit true continuation marker. Neither link
accepts extra qualifiers. These checks reject data for which rounding,
truncation or ignoring a field would select another computation.

### Historical Python fixture boundary

Qualification uses the four Rust section projections captured for
the #340 review. Their IDs are pinned in scripts/qualify/run.py. A
missing or failed writer, absent manifest, ID mismatch or incomplete
parity verdict fails the affected suites. The qualification runner
supplies its own Make variables for spelling and slot paths. Standalone
Make invocations may still select exploratory paths. They cannot
qualify the engine.

The 62-document corpus has two supported originals and 60 documents
containing the literal marker `<unk>`. Require exactly those 60
alphabet refusals and compare the corresponding 60 supported controls
with the research encoder. Compare all 62 original decodes, including
partial words. The original unsupported strings have no claim of native
encoding parity. Public CI runs the runner and output comparison tests.
Historical model comparisons require the pinned private assets.

### DB-74 work reconciliation

The frozen TSV stays unchanged. In the single pending request for
B1.2 resume.reads and resume.held, the reference charged five reads
per history and two per candidate projection. The typed head, owner
and candidate-presence checks cost three per history. The typed
candidate row costs one. There is no predecessor relation in this
fixture. Admission costs five, the trigger one history, the request
three fields, the two sources one history plus candidate projection
and eligibility each, and the effect three. That gives 32 before and
24 after. Both use seven scratch values and deliver word 1 at time 1.
Both arms at insufficient limits refuse binding readiness.

The comparator independently frames these two rows from those
counts. It verifies the old digest before applying the change and
requires the new digest exactly, retaining the original refusal
strings, observation classes and cold replay obligations. All 208
other probes must match unchanged. The Rust fixture also asserts the
new work count directly. This reconciles six arms, including the two
successful perturbations. It is not a claim of 630 unchanged hashes.
