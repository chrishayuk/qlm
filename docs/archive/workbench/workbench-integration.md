> Historical assessment from the preview programme. See the [current Workbench guide](../../workbench.md) for supported commands.

# Workbench and Foundation integration

30 December 2026 · Workbench is the first external consumer. Runtime owns
the public contracts and benchmark interfaces. Foundation owns model behaviour.
Workbench owns experiments, rendering, orchestration and reporting. Both
must be usable independently. This is a working plan, not an API declaration.

Foundation confirmed the priorities on 30 December. Gate 0 at `369fd4df`
is an external probe only. The Runtime team delivered an experimental
TS-001 worker, including acquisition and scoring, through the CLI. The
[verification record](workbench-verification.md) covers both experimental
and baseline workflows. A refused request never selects a different engine.

| Step | Fixture requested from Foundation | Packaged Workbench acceptance |
|---|---|---|
| 1 · Open and inspect | Pinned computation with distinct uses of equal forms, over 512 nodes in total, small page budget, stale pin | Verify identity, execute, select one contribution and traverse ordered uses, qualification, evidence and observation. Mark truncation and refuse stale pins. |
| 2 · Learn | Small explicit training input, budgets, progress, cancellation, insufficient budget | Show attempts, accepted computations, cost and stop reason. Only published revisions become selectable. Cancel without losing earlier work. |
| 3 · Predict | Sealed next-word row, vocabulary, prior, alternatives, missing evidence and reversible intervention | Compare IDs, full distribution and witnesses with CLI. Withdraw one directed use, verify an unrelated use, undo and cold replay. Preserve the log. Accept a poor prediction. |
| 4 · TinyStories | Named training and validation slices with separate identities and boundaries | Train, save, quit, reopen exact revision and reproduce one prediction and a bounded continuation. Record unknown and END handling. Inspect and save an intervention offline. |
| 5 · Evaluate | Frozen unrestricted, restricted and teacher-forced requests with explicit coverage and denominators | Keep gold out of inference. Compare sealed rows to CLI before scoring. Distinguish refusal, unrepresentable, END, abstention and incorrect. Record exact protocol and split. |
| 6 · History | Two revisions with a gain, a loss and an unchanged control, plus withdrawal | Select a changed case, show evidence from each original revision and identify what changed. Make a replay a new run. |
| 7 · Research | Experiments 1 and 2 with controls, frozen vocabulary and matched scratch costs | Reopen original failures after learning elsewhere. Separate extended reach from amortised savings and improved learning strategy. Include failed attempts, maintenance and total costs. |

Runtime confirmed TS-001's proposed 100 → 120 story scenario with 80 → 100
resume control. Use exact case, ASCII whitespace, original line boundaries,
frozen training vocabulary [0,60), scoring-only UNK ID 0 and no END. Stop
on UNK or limit. Only declared ablations are supported. Restore via unmodified
pin and exact replay. The initial baseline uses a different protocol.

For each handoff Runtime supplies a versioned public invocation, fixture,
expected observation, refusal and limits. Workbench records the exact engine
and app builds, raw replies, comparison and interactive outcome. Report
missing fields directly to Runtime and Foundation and update this file as each becomes
available. Offer unsupported controls as unavailable with the reason.
Independent changes in either worktree never require the other to pause.


## Delivered capability matrix · 30 December

| Capability | Experimental Foundation via Runtime | Separate occurrence baseline |
|---|---|---|
| Open | Bounded info, pinned RPC, local parent and child receipts | Verify individual revision and local training receipts |
| Learn | NUL-separated stories, CLI fit, published 80 and 100 stages, append 20 to local 100, clocks and approvals | Text lines, trials, limits and ledger |
| Predict | Full frozen row, raw masses, seeded generation up to 32 steps, stop reason, compare up to four models | Greedy or sampled output and occurrence paths |
| Inspect | Engine references and paged, directed witnesses by outcome. No positional trace for generated steps | Occurrences, editable links and active paths |
| Experiment | Record and cold replay. Withdrawal unavailable | Remove, inverse and unrelated control with exact replay |
| Score | Held-out panel, four views, raw reports and published summary, per-story change | Exact first-token batch, up to four pins, graph drill-down |
| History | Offline recordings, checkpoint receipts and panel reload | Offline experiments and diagnostic rows |

**Next requests to Runtime** in order of integration value

1. Pinned withdrawal with a declared unit, retained original, matched unrelated
   control and exact replay. Supply occurrence and source spans per generated
   position and a trace for a failed held-out target.
2. Freeze split and vocabulary identities in the report along with per-case
   raw target probability, abstention semantics and explicit restricted-choice
   support. Reject mismatched protocols before benchmark comparisons.
3. Restore historical protocols one at a time, starting with LT-94 and QLM-CAP.
   Expose attempts, accepted computations, rejected candidates, reuse, graph
   changes and comparable scratch and continuation costs for learning curves.

Workbench reports only the current experiment. Approval of a new stable
interface, production rollout and independent review remain separate gates.
