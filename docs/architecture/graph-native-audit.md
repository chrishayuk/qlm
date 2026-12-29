# Graph-native audit of the unification stack

Owner decision, 18 December 2026, [principles §2.7](principles.md). Scope is the production
document, prediction and execution paths at 6e70a37, including the 71f3d8d and 815eb3b review fixes, compared with 4f7215a. Experimental
quantity patches are excluded. Paths below start at crates/qlm-block/src unless specified.
This is a gap register. An entry does not certify production compliance.

## How to classify a reduction

* **Recoverable projection (P)** means the original identities and dependencies remain
  addressable in live state or can be regenerated exactly from that state and model data.
  The projected scalar need not itself be invertible.
* **Model approximation (A)** means a declared measure, window, learned summary or
  budget intentionally treats some inputs alike. State what the model can no longer
  distinguish. Keep the input witnesses if later operations need them.
* **Semantic loss (L)** means at least one needed distinction is absent from the next
  computational state. **L-history** means earlier evidence is still inspectable via a
  log or replay. **L-identity** means the distinction was never represented or cannot
  be recovered even from that projection's source. In particular a word occurrence is
  not a proof of a distinct referent.

Classify at the boundary where a later read consumes the result. A useful approximation
for a score can still cause loss when used as the sole identity for a write.

## Per-PR review

| Change | What remains causal and shared | What it still cannot establish |
|---|---|---|
| #195 scoring evidence | One scoring arithmetic, visible candidate terms and pooled vectors. A vector can be checked against its contribution. | A matching dot product does not recover directed roles or eliminate hash collisions. |
| #196 admission | Content-addressed program data, verified execution, common library and reference checks. | A supplied program and unfitted operation entry do not show learned use. The gate still controls eligibility. |
| #197 historical evidence | Replays the prefix, checks route sums and copy additions. Active slot, value, Boolean, after-answer and in-word projections return NotCovered. | An inspection record does not make expired Results usable. A projected weight alone must never count as complete source coverage. |
| #198 addressing and effects | Stored edges control the slot read and supplied effect bindings. Operand ids survive in derivation links. | Maximum-path aggregation, word-keyed entities and destructive slot writes remain. Proposal and application now share the rejection check. |
| #199 selection | Ordered arithmetic is shared. The tests retain alternative witnesses and reverse a prediction. | The standard proposal still carries outcome weights. The live fixture supplies its own retention and likelihoods. No joint learned decision has been demonstrated. |

## Production path inventory

| Path and boundary | Class and surviving information | Gap or acceptance test |
|---|---|---|
| Document push, compose/session/push.rs and token_graph | P. Token ids, positions, origin and transitions preserve distinct occurrences. Features and indexes are derived. | Rebuild and edit one occurrence while preserving a second equal one. A shared word label cannot serve as entity identity. |
| Block, heads, route, readout and corrections | A for weighted projections, signed and dense features, history counts and log-linear logits. P for addressed Token rows still on the graph. | The output row cannot recover its sources. Keep source ids, route weights, projection and feature provenance separate from the chosen token. |
| Story context, story/read.rs and story/session.rs | A for window, distance and admission. P for retained graph tokens. Flattened keys alone lose occurrence identity. | Preserve admitted occurrence order and distance. A4 must retain parity while retiring the array route. |
| Copy, copy_read/operator.rs | P for the addressed prefix. A for gathering followers by word. L-history when settle records only the best place as the reading. | Preserve all matching source and successor pairs through observation. A lower-ranked occurrence can explain the next word. |
| Exact memory and mask, exact/operator.rs and compose/evidence.rs | A for aggregated context counts and membership. P for recomputing the mask from Tokens. Training occurrence identity is absent from counts. | Keep count source and history references. A score adjustment asserts no new relation. |
| Evidence read, evidence_read/compute.rs | A for accumulating recency, context and topic by word. P where per-use terms remain reproducible. | Keep uses separate from totals. Check repeated uses and same-word edits. |
| Spelling, compose/spell_step.rs | A for equal-spelling grouping. P for stored symbols, key and source Tokens. L-history for alternative attribution after scratch disposal. | Retain source witnesses across EOW independently of the surface string. |
| Slot and post continuation, slots/mod.rs, slots/read.rs, compose/slot_step.rs | L-identity for one Entity per word. L-history for replacing a relation and selecting the first subject occurrence. A for continuation counts and deterministic subject/focus rules. | Requirement 37 needs stable semantic ids, mention edges and versioned relations. Two people named Tom must remain separable. |
| Graph walk, qlm-block/src/reads/walk.rs | A for maximum or summed weight per destination. P for the input edges while still live. L-history if only the winner survives an update. | Keep path witnesses before gathering. Multiple traversals may repeat the same evidence. Distinguish duplicates from independent paths. |
| Focus and comparison, compose/slot_step.rs and compare.rs | A for caller focus and excluded lists in standalone APIs. The composed step derives focus by span rules. Comparison takes the first entity with state, then cosine threshold and recency with an id tie-break. | Declare candidate discovery on graph state. A second entity or a role reversal must not silently disappear behind the first match. |
| Frame, gate and scorer, compose/numeric_step and quantity/scorer | A for text fallback, word counts, gate threshold, hash buckets and normalised word means. L-identity for roles absent from the frame. | On a closed gate no derivation competes. Swapping giver and recipient preserves the word multiset. A pooled mean alone cannot encode direction even if other features distinguish the cases. |
| Value and Boolean reads, quantity/read.rs and quantity/graph.rs | A for marginalising equal answers. L-history when selection passes only output ids and weights to settlement. | Keep Result, ordered operands, comparison pair and relationship versions. Distinguish agreement on the answer from agreement on its explanation. |
| In-word and after-answer, quantity/read.rs | P for a still-live expression prefix. A for scalar read posterior and END weight. L-history if completing the word closes the only access to unresolved witnesses. | Carry explanations through the sign, spelling, EOW, intervening words and END. |
| Derivation choice, compose/numeric.rs, numeric_step/settle.rs and frame_state.rs | L-history. The leading answer's first support is committed early. Said spans can link multiple supports. said_result reuses one eligible Result by weight then id. cycle/selection.rs expire cuts pending links. | A trace can list both proofs while a subsequent computation can use only one. Test later reweighting of the alternative under a different question. |
| Cycle, invocation and capability address, cycle/driver.rs and invoke/step.rs | A for beam limits, supplied operation sets and policies. L-history for alternative parents or application orders if only the first template survives. Applying all candidates can repeat work. | Share only proven equivalent pure work. Keep independent parent assignments and charge attempts, fan-out and retained edges. |
| Effects, effects/mod.rs and effects/state.rs | P for version links, role edges and a bound numeric source node. A literal has no occurrence provenance. | An edit to one operand changes its dependants only. Never substitute a literal for an addressable operand or promote incompatible branch effects together. |
| Distribution scheduling, cycle/distribution.rs, cycle/selection.rs | A for fixed operator order, gate, floor and aggregation. L-history if settlement receives no action ids. | A shared scorer and reduction alone leave separate decisions. Require one eligible action set and a distinct observation step. |
| Edits, reconstruction, expiry and generation | P for derived rows rebuildable from live graph state. Replay alone is weaker. L-history where reconstruction is the only way to make an alternative computationally available again. A for greedy or sampled id choice. | An ordinary cue must reweight live state without replay. Historical edits must preserve epoch safety and reverse bit for bit where the original state is restored. |

### Where superficially similar paths differ

* **Hybrid block.** model/execute.rs retains the sequence and role filters alongside graph
  route and value reads. Static, HMM and attended role weights (role.rs), optional associative
  top-k retrieval (memory.rs) and readout products are A. Token provenance can survive
  separately. No inverse from a role vector to a uniquely bound entity is implied.
* **Story.** story/session.rs uses recent StoryState sentences by default. Admission on the graph path
  filters graph sentences before windowing and assigning distances. Both become ids, distances and keys in
  story/read.rs. The count, trigger, class redistribution and opening corrections in
  story/mod.rs are separate A paths. In readout/rows.rs offset lookup is P while source
  Tokens exist. DecayedMean is A, with rebuildable running sums. Preserve origin weights
  and exact attestation filters on rebuild.
* **Two gate feature sets.** compose/numeric_step/address.rs can bin record count,
  question records and prior said values, newest word kind and two acquired classes.
  This optional model data and the default word key are different approximations.
  Both can exclude a derivation before it runs. boolean.rs maps comparison status
  through a table, separately from numeric answer marginalisation.
* **Three invocation contexts.** capability_address/mod.rs discovers library-backed
  Capability nodes and scores declared graph features using a counted table. This differs
  from supplied scores in standalone APIs. quantity/derive_cycle.rs uses the ordered
  supplied and acquired operation set with exhaustive invocation and scoring after
  execution. It does not run the generic effect and dense beam search. cycle/template.rs
  keeps input and constant indices while sorting step content ids. Equal-valued inputs
  in different positions need not share identity. cycle/scoped.rs releases non-kept chains
  and can remove rejected evidence. This is L-history where the released witness is
  required later.
* **Authority.** compose/reconstruct/authority.rs distinguishes authoritative Token,
  Capability and committed Result fields from derived rows and edges. The separate
  committed transition log enables historical reconstruction. Reproducing a previous
  view gives neither present eligibility nor proof that a binding was ever represented.

## Priority discriminators

1. Create two independently editable entities with the same name. Change a mention binding,
   then an ownership edge. Hold words and values fixed. Query current and prior holdings.
2. Keep two equally expressed Results alive. Move only a role edge. Require a subsequent
   computation to follow the revised binding. Test a rare witness across a sentence boundary,
   incompatible branches, duplicate aliases, refusal, replay and inverse edits.
3. Compare the frozen pooled feature with a declared graph address over ordered roles and
   contextual occurrence rows. Hold the multiset fixed, swap direction, include a sham edit
   and remove the role edge. Measure binding recall, next-id loss, activation on narrative
   controls and execution cost. No fitting before delivery and E3 agree on the split.

The shared driver must account separately for observation, reweighting, commitment and
retirement. See [the retention proposal](deferred-commitment.md) and [joint choice](transition-choice.md).
Graph edits to supplied relationships test execution. Learned construction and autonomous
navigation require distinct evidence.
