# A joint decision at a word boundary

**Proposed interface for E3 review, 18 December. No fitting or checkpoint change.**

A distribution step currently chooses the first applicable operator and proposes its
output at log weight zero (`cycle/distribution.rs`). The numeric read tests the counted
weight before its scorer sees the operations (`compose/numeric_step/offer.rs`). Once open,
it can commit a derivation before an id is emitted. Sharing score validation and numerical
reductions leaves all three decisions in place.

## Minimal extension

Keep one position, one driver, one input distribution and one output row. The ordinary
continuation action references the input row, so it offers *every* language token. It costs
one action, regardless of vocabulary size. A copy, slot or other read moved into the choice
must come out of this row first. Otherwise it votes twice.

| Existing seam | Proposed delta |
|---|---|
| `Operator` and the distribution step's read phase | A participating operator describes bounded possible actions by addressing the graph. Existing deterministic operators remain ordered transforms. One declared group of participating reads consumes the same input row. |
| `Scored` in `cycle/scorer.rs` | Add an alternatives view of the position and ordered action references. Call the existing checked scorer once for the set. Do not concatenate independently normalised step probabilities. |
| `Selection` | Consume the one posterior with the existing expression kernels and ordered reductions. Expose the source-level terms before gathering by observable id. |
| `Output` and `Physical` | Same row and budget accounting. Charge discovery, scoring, attempted work including refusals, retained candidates and pending expression state. |
| `advance`, `settle` and `GraphWrite` | Update the posterior on the observed id, release losing regions and commit a resolved choice. The read itself never commits an utterance. |

The present `Scored::Proposal` supplies a Partial and an operation count. Its
`Executed` counterpart arrives after the cost is paid. Add a proposal-time
`Scored::Alternatives { position, actions }` with `want = actions.len()`, preserving
proposal checks for cardinality and invalid scores. The driver owns discovery and
canonical ordering. A scorer can inspect the descriptors and graph but cannot insert
a destination. Require finite CONTINUE and refuse an invalid row atomically.

The present `ReadProposal` holds gate, outcome weights and scale. Its binary
`Selection::posterior` cannot recover separate witnesses from an outcome total.
Extend the proposal representation with a joint variant containing action references
and normalised log weights. Keep the original variant and arithmetic for v1. Reduce
terms by id with the existing ordered reduction, retaining a parallel key per term
until settlement. Do not chain binary mixtures or introduce a new step kind.

The action is a view over graph state, not a new store. Its key is the position and epoch,
operator content id, ordered source anchors with role and version, and expression reference.
Store the directed path witness, including occurrence offsets and predecessor edges. A
model capability refers to its library id. Retrieve the exact operand values from those
nodes at application time. Keep the selection policy id, bounds and provenance with the
decision. Origins outside the live epoch, invalid domains, expired operands and rejected
Results are typed refusals. A missing relation is not a licence to substitute an equal value.
No caller supplies a list of destinations. A position addresses its own eligible alternatives.

## Comparable scores without a compute switch

The E3 reference is mid-training's 15 December specification, sections 1, 2, 4 and 5.
Use one conditional distribution over bound actions, including CONTINUE. A useful
parameterisation for review is

```text
score(a) = u(graph, source group) + b(graph, a)
           − logsumexp{b(graph, j) for j in the same eligible group}
P(a) = softmax over all actions of score(a)
```

CONTINUE is a singleton. A group is identified by model data. The subtraction ensures
that merely enumerating more bindings does not buy a read extra prior mass. Deduplicate
identical bindings first. Two derivations with different operands remain distinct even
when their values match. The scores are fitted together against the same objective and
normalised before any winner is selected. There is no preliminary yes/no decision.
A useful alternative calibration test replaces every group score by a shared per-action
utility with an explicit reference measure over bindings. Compare both at fixed budgets.

The old counted λ can enter as one smoothed log-odds feature with its support and missing
indicator, computed under the same feature contract for all sources with prior evidence.
Use a finite declared clip and a learned coefficient. No eligibility test reads λ. Compare
with the feature removed. Preserve the original threshold and mixture order for existing
checkpoints. The v1 path remains the frozen control. Do not silently reinterpret its weights.

For a first fit, use statistical estimates or a conditional log-linear fit on disjoint
decision records. Keep candidate distributions and execution frozen. Credit ambiguous
outcomes by local latent assignment over complete spans. Include wrong-operation matches,
copied answers and shuffled outcomes as controls. No gradients cross a component.
The causal population and the delivery gate are evaluation only.

## Universal eligibility with selective execution

Eligibility requires graph and type compatibility, never task keywords or a family-specific
threshold. Discovery produces cheap binding descriptors before execution. Use a shared,
caller-bounded frontier in the existing cycle, with deterministic ties by action key.
Do not enumerate unbounded tuples just to compute a normaliser.

1. Keep the input distribution available. Address inexpensive known values and deferred
   invocations together. Score using only facts already on the graph. A post-execution
   margin such as E3's M cannot decide whether to do that execution.
2. An unresolved frontier entry must bound the **total** mass of its descendants, including
   multiplicity. For fixed proposal scores, a bound on remaining probability is
   `U / (Z + U)`, with completed weight sum `Z` and total remaining weight bound `U`.
   A largest remaining logit alone is insufficient. If scores can change after execution,
   use certified lower and upper masses or make no error guarantee.
3. Expand in descending bounded influence, with work as a declared cost and stable tie
   breaker. Execute through the existing bounded transform and `qlm_program::exec` in
   scratch regions. Stop exactly on exhaustion, or approximately under the declared
   E3 mass tolerance. Record unresolved mass separately from refusals. When no valid bound
   exists, report a budget refusal or explicit truncation. Never claim an epsilon guarantee
   for top-k alone. Exhaustive execution is the small-graph parity oracle.
4. An unexecuted or refused contribution cannot assert a fact. For bounded approximation,
   route residual mass to the input distribution and report it. With fixed action weights
   and normalised emissions this changes the next-id distribution by at most that mass in
   total variation. The bound is per position, not a sequence guarantee.

## Observable agreement and graph commitment

For each action retain its selection mass, expression distribution and separately validated
result confidence. Mix uncertain mass into language as in E3. Allocate this fallback as a
language branch once per span. Reapplying the confidence independently to each character
would penalise long values. Sum matching emissions in canonical order only at readout.
For example, if the language contribution to “five” is 0.05, two distinct derivations
contribute 0.21 and 0.08, and no other action emits it, the probability is 0.34. The three
paths still exist. They receive posterior weights 5/34, 21/34 and 8/34 on observing it.

Carry those path weights across SPELL, sign, digits and EOW, updating by each observed
piece's likelihood. At completion write the posterior and its evidence on the graph.
An unambiguous accepted Result gets `derived_from`, operation id, expression span and
version links. With ambiguous provenance retain the alternatives as weighted hypotheses.
Do not assert several mutually exclusive facts or pick one by value equality. A later
address can resolve a hypothesis. Re-address the accepted graph for the next ordinary
language step. Reconstruction must recover the entire decision from the committed log and
model content ids. Caches must be discardable.

## E3 review before any fit

The proposed factorisation agrees with E3 on CONTINUE, count neutrality, fixed confidence,
span posteriors, the trace and v1 parity. Decisions still owed by mid-training and delivery
are how to represent unresolved identity at commit, which features are available before work,
whether the proposed residual-to-language policy is acceptable, and the calibration data split.
The E3 epsilon rule bounds omitted expression mass. Extending it to execution requires the
frontier bound above. The current grouped correction alone does not provide that bound.

Test singleton language identity, duplicate aliases, equal values on distinct edges,
permuted enumeration, role and historical interventions, stale operands, no mass, all
refused, partial spelling collisions, budget accounting and cancellation. Require exact
parity against a small eager graph and bit-identical v1 execution on all frozen references.
Report binding and operation recall before and after budgets, false invocation on prose
with and without quantities, held-out log loss, CPU and work per id, tail latency, retained
memory, refusals and mass omitted. A later pronoun or ordinary word must depend causally on
the committed state, independently of its emitted surface form.

This proposal concerns weighted selection. It uses the one working graph, the existing
driver and model graph, and local statistical learning. It does not add a task-specific
router, a second prediction path or a private history.

### Minimum review record

A development record binds engine and package hashes, checkpoint manifest, population and
configuration digests to epoch, position, observed span, graph prefix and eligible keys.
For each key record group, role witnesses, score terms and support, bounds, work attempted,
refusal or emission, confidence, posterior after each piece and settlement writes. Include
the language input row reference, retained and unresolved mass, policy and budget. Evaluation
labels join after the decision. They are never inputs to eligibility or scoring.

For the proposed grouped score, enumerate *descriptors* exactly in the first bounded
reference. First fix every group denominator. Lazy execution can then sum the known
pending probabilities directly. A cap hit before descriptor enumeration finishes is a
discovery refusal unless valid group bounds exist. A singleton group's binding score
cancels, so its group utility must carry its evidence. A single group containing all
computations with an independent binary gate would recreate the original split.
Check that an edge edit changes the appropriate bound action even when the group size
and observed value are unchanged.

[Deferred commitment](deferred-commitment.md) specifies the proposed DEL4 invariant
across observations. Settlement can record an unresolved posterior. Only a resolved
fact may be promoted. A residual bound must be updated after every observation.
