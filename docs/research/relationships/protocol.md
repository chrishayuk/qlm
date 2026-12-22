# REL-002–012 and ADDRESS-001 • Prospective protocol v1

22 December 2026 · [REL-001 baseline](README.md) · Research design only.
No acquisition, population lock, sealed evaluation or Native 2 qualification here.
The primary claim is reuse of a relationship acquired from data by another capability
on an unseen composition, with unchanged Rust source across acquisition and use.

## Architectural scope

| Principles §5 | Constraint on every arm |
|---|---|
| Element | Learn representation and addressing. Test state persistence, transformation and expression separately. |
| Shared state | The session graph owns occurrences, alternatives, results and dependencies. Rebuild caches from it and the frozen model. |
| Contracts | Rust Address, common weighted selection and qlm_program::exec for capability execution. Use normal writes, budgets and five decisions. |
| Learning | Counted relevance or local statistical fit to its own observations, bounded program acquisition where supported. No propagated credit, neural features or external semantic decisions. |
| Generality | Same model and invocation across queries. No parser giving roles, hidden labels, lookup table, supplied chain, benchmark routing or answer restriction. |

## Questions and falsifiers

Each contrast starts from ordinary language input. Graph interventions on a separate
copy diagnose the mechanism. A manually constructed edge earns no construction credit.

| REL | Held-out contrast | Required observation |
|---|---|---|
| 002 | Fit examples of a new association, then omit or shuffle their pairings with marginals fixed. | The correct directed occurrence is written and consumed more often after intact acquisition. |
| 003 | Cross argument reversal with mention order, balancing first and last mentions. | Direction follows roles when order disagrees. Reversal changes the consumer. |
| 004 | Pair active and passive descriptions, then exchange participants within each voice. | Same semantic roles across voice under the known occurrence correspondence, opposite bindings after exchange. |
| 005 | Cross equal and unequal expressions and values. Exchange downstream payloads between identical observations. | Both witnesses survive. Only the chosen dependency moves the downstream result. |
| 006 | Hold out entity combinations, then whole lexical families. Include unseen spellings separately. | Transfer survives renaming. Report token collisions, unknowns and refusals without filtering. |
| 007 | Insert zero or four independent sentences before use, with and without a same-form rival. | The selected occurrence persists and remains eligible, or explicitly waits for missing evidence. |
| 008 | Exchange the time of conflicting updates independently of narration order. Query before, after and as of the old event. | The appropriate version changes, historical evidence stays readable and unrelated state is identical. |
| 009 | Independently acquire three links and withhold their composition. | Every link causally controls the later operand and unrestricted generation under the panel below. |
| 010 | Withhold all relationship labels, compare intact and shuffled observations on two domains. | An inspectable learned distinction transfers. Removing it selectively removes the advantage. Supplied categories fail discovery. |
| 011 | Keep endpoints fixed, cross two roles or revisions, change only the relationship used by a later capability. | Consumer dependencies identify that relationship. An endpoint-only trace is insufficient. |
| 012 | Cross short/long text gaps (0/4 distractors) with short/long graph paths (1/2 hops), matching content. | Compare sequential, relational and joint evidence by cell. Claim replacement only if removal of sequence features preserves success in every cell and chronology controls pass. |

Use identity, ownership, attribute, containment, quantity, comparison, spatial and
temporal cases as sampling strata. Include explicit negation, contradictory evidence,
causal dependencies and provenance probes. These are evaluator categories only.
Contradiction without a resolution rule should retain alternatives. Absence is not negation.

## ADDRESS-001 • One checkpoint, five requirements

Use the same cumulative fit across all five tests. Require complete paired success for
independent fact permutations (invariant), chronological permutations (change iff final
state changes), duplicate quantities (correct ordered operand IDs), voice changes
(equivalent roles), and delayed use (consumer reads the earlier choice).
Compare mapped identities across paraphrases, never raw IDs across independent graphs.

**Delayed use.** Capture an object before any destination is given. Save the prefix.
Require an inspectable live reference with unresolved destination. Append rival mappings
in either order and ask both crossed queries from copies of the same pre-query graph.
Change ownership before versus after capture. A later owner change must not move the
captured object. Change that object's payload after capture in a second panel with a
known initial payload. Independently ask for the captured value, current dereference
and historical value. Log the actual read version. Remove the late mapping, restore it,
then repeat with a budget too small to complete search. Distinguish missing support,
pending identity and incomplete search. No answer by fallback counts.

## REL-009 • Primary panel

Gym keeps the owner's examples, all structural three-link variants and reversals
out of fitting, tuning and development scoring. Reserve fresh hidden realisations.
Exclude exposed Maths 006A/007, acq2, diagnostics, templates and descendants using
Maths' exposure inventory plus family, ancestry and vocabulary review. Never use
development prompts as evidence of transfer. Two blind readers must agree on keys
and timing before lock. Replace ambiguous families before scoring only.

Acquire holder to object, object to property and property to outcome from disjoint
single-link corpora. Run all six acquisition orders from the same parent with equal
per-link examples and limits. Save each stage, isolated fits and three leave-one-out
fits. Recheck earlier links, delayed use and language at every stage. Use a single
predeclared order (holder, property, outcome) for the primary comparison. Report
the other five individually. No best-order selection or order robustness claim if
an order is unsupported or fails.

Each scene has two competing holders and two distinguishable objects of the same
kind. Property statements identify the object without repeating the holder. Cross
all eight independent mapping swaps with both queries (16 responses). Trace the
object, property and outcome even when two swaps cancel. Add a three-holder panel
with independent cyclic rotations of each mapping (27 combinations × 3 queries).
Balance statement order, names, lexical rows and distractors across bundles.
A binary parity shortcut cannot establish success.

## Causal controls and scoring

* Compare frozen parent, matched lexical/position fit, position omission, learned
  relationship fit and joint fit on identical inputs and budgets. Report surviving
  order cues. Use matched shuffled-link and missing-link controls. Mark unsupported
  arms untested. Never implement an alternate predictor for a missing arm.
* With tokens, weights of the model and lexical rows fixed, redirect one relevant
  edge at a time. Separately edit selection, actual membership, role and identity.
  Verify the written graph before scoring. Compare wrong valid intermediate, constant
  intermediate, reversed downstream mapping, unrelated edit, structural sham,
  restoration and two cold runs. Log which predictions survive each deletion.
* Sweep rival absent, zero (expect typed refusal and unchanged state), 1e-12, 1e-9,
  1e-6, .01 and tie with target weight fixed. Distinguish two legal derivations to
  one Token from two equal-form Tokens. No duplicate mass for identical support.
  Keep unrelated bindings exact. Inspect eligibility and member weights before pooling.
* Record construction, persistence, address candidates and weights, selected witness,
  committed scope, retained alternatives, actual ordered consumer dependencies,
  unrestricted first answer and rank separately. Report complete scenes, intended
  flips, unwanted flips, unresolved cases and refusals over all scheduled trials.
  Diagnostic clamps never contribute to ordinary accuracy.

**Research decision fixed before scoring.** Use 24 independent hidden family bundles
per primary contrast, balanced across familiar and unseen vocabulary. A bundle passes
only if every required answer and dependency in its paired scenes passes, including
both REL-009 panels for composition. Score missing outputs as failures. Require at
least 20/24 complete bundles per claimed contrast and a positive lower bound on the
paired complete-bundle gain against each matched lexical/position and missing-link
control for REL-009. Resample whole paired bundles within vocabulary strata 10,000
times (seed 22012026), use the 2.5th and 97.5th percentiles and report raw discordant
counts. Secondary contrasts are descriptive. Exact sham, restoration, duplicate
support, unaffected behaviour and deterministic replay are mandatory. A missing
consumer trace blocks the mechanism claim regardless of accuracy.

Report examples and CPU time to acquire, peak RSS, checkpoint bytes, p50/p95
latency, visited nodes, edges, retained witnesses and executions by gap, fan-out and
depth. Compare held-out story negative log likelihood, loops, incomplete generations
and prior skill loss to the parent. Report regressions separately. Delivery owns
Native 2 retention and release criteria. No corpus expansion based on this screen.

**Before any run**, freeze this version and deviations, Rust revision, candidate and
parent hashes, fit order, corpus and split manifests, generator seeds, exposure audit,
normalisation, output keys, cancellation and explicit time, memory, path, search and
write limits. Gym retains sealed keys. Engine verifies supported interventions and
consumer visibility. Guardian reviews combined authority and information loss.
If a control is unavailable, record the gap before unsealing. Register amendments
as new versions and retire exposed families. No new production mechanism is proposed.
