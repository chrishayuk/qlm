# ADDRESS-001 • Open consumer test

Development only. Run after DB-67 parity and member inspection, before MATH-007,
REL-009 and Native 2. Keep all prompts, variants and traces outside acquisition
and sealed sets. No LARQL dependency. This is the first consumer check within
[ADDRESS-001](protocol.md), subject to [amendment 01](amendment-01.md).

## Readiness finding on 22 December

On main `42a37bc8` and the reviewed [DB-67 draft](https://github.com/chrishayuk/qlm/pull/324),
[SelectedRead::found](../../../crates/qlm-block/src/selected_read.rs#L130)
deduplicates words per source, discards words shared across sources, and returns
word IDs and weights. Even for a unique word, apply returns the prediction row
and cost counters. [Session evidence](../../../crates/qlm-block/src/compose/session/evidence/steps.rs#L178)
reports lexical contributions on main. The source graph can remain intact while
this path produces no durable record of which member was chosen. Engine confirms
no ordinary pinned member consumer yet. **Blocked before execution** on this path.
Do not substitute a diagnostic traversal for a production consumer.

## Smallest discriminating run

1. Use an exposed two-source fixture. Give each source a distinct occurrence
   of the same known form. Make both downstream payloads available before use.
   Keep a unique-form control to distinguish suppression from reference loss.
   Require a normal producer to retain one member. If only the clause is selected
   or the support is tied, report that stage and stop. Do not inject a winner.
2. After the ordinary prediction pools evidence, record the actual retained
   occurrence, directed support, role, scope and revision. Save the logged prefix
   before the later operation. Fork both source queries from the same pre-query
   state. Use independent clean branches for every query and edit.
3. In one run keep the session live. In a fresh process reload the frozen checkpoint
   and reconstruct the prefix solely from logged input and edits. Drop every
   diagnostic handle. Invoke the same ordinary downstream capability in both.
   Match by occurrence provenance across graphs. Require its actual operand and
   dependencies to trace to the retained choice, with bit-identical predictions.
   A fresh lexical lookup reaching the same answer is insufficient.
4. Hold text, lexical rows and selection weights fixed. Separately swap membership
   before capture and exchange the two payloads after capture. Verify the actual
   graph edits. For a crossed two-source probe, these are the required outcomes.

| Membership | Payload assignment | First source uses | Second source uses |
|---|---|---|---|
| original | original | A → X | B → Y |
| exchanged | original | B → Y | A → X |
| original | exchanged | A → Y | B → X |
| exchanged | exchanged | B → X | A → Y |

A and B label observations for scoring only. X and Y label distinct consequences.
The double exchange restores answers while reversing the required operands.
After pooling, perturb only the retained reference on a separate branch if the
shared intervention API supports it. Require the downstream dependency to change
without changing the original lexical query. If no dependency trace or intervention
can distinguish a fresh lookup, report unidentifiable. No claim from accuracy alone.

5. Verify unrelated edits, duplicate paths, sham, restoration and two cold runs.
   Require exact unaffected predictions and dependencies. Record each stage and
   refusal. Exclude resolved numeric Result pins, independent offer eligibility,
   equal-value arithmetic and [late binding wake](d1-d2.md) from this score.
   No missing operand is needed in this test.

Advance only after all eight crossed uses match in live and cold execution and
the causal controls pass. This establishes use on the open fixture only. It
does not qualify learned selection, permit unsealing or change the 24-bundle rule.

## Historical negative controls

These open observations used the DB-67 development path with frozen MATH-005.
Keep the exposed families outside acquisition, tuning and qualification.

**Earlier selection.** On 32 duplicate-count prompts, exchanging active
Selects weights changed all 32 distributions and 16 top tokens. In independent
sessions, after generating one unedited greedy token, exchanging those same
weights on the previous Token changed **0/32** next distributions. The probe
checked the applied edges, exact restoration and replay. Two processes produced
identical summaries. The generated tokens missed the requested counts. This
bounds the immediate effect of a late edit. It cannot exclude earlier capture,
a later consumer or fresh addressing.

**Same-clause twins.** On four repeated-word prompts, detaching either twin
alone preserved the projection and row. Detaching both changed all four rows.
After one fixed observed token, removing historical Selects changed **0/4**
rows and removing current Selects changed **4/4**. Two runs repeated the same
four cases. Neither twin was established as the chosen operand.

**Separate clauses.** All 16 endpoints survived across eight prompts. The
queried source ranked higher in all eight. Both distinct forms entered in
four mixed cases. No shared target form entered in the four equal cases.
The [primitive inventory](primitive-inventory.md) identifies the missing
producer write. These controls cannot earn downstream or cold handoff credit.
