<!-- Every production PR answers these (AGENTS.md, the constitution). Docs-only and test-only PRs may answer "n/a". -->

<!-- At every major integration milestone, link the independent five-part review
from docs/architecture/guardian.md#major-integration-review on the combined SHA.
Record pending verdicts explicitly. Keep all thirteen headings. Use the final six for research qualification too. -->

## What did we unify?
<!-- Architecture review. Which predictions still work without the graph relationships? -->
<!-- Give the Rust CLI reproduction without Python, including acquisition and inference
where applicable. Trace the same graph evidence through both. Name any untested stages. -->

## What did we remove?
<!-- Hidden computational dependencies. Trace every changed input to its last consumer.
Give removal, perturbation, substitution, restoration and cold replay results, including
termination and deferred work. Which effects survive in shared machinery? Name gaps. -->
<!-- Link the deletion diff, migrated callers and Python debt IDs before and after.
Identify any independent references and show that their outputs cannot enter the model. -->

## Which principle does this advance?

## Where is semantic identity preserved?
<!-- Information loss review. Which distinctions survive each reduction for future reads?
Show how one dependency can change without invalidating another. -->

## Relationship-only intervention
<!-- Causal behaviour review. Give the predicted direction, removal, irrelevant-edge,
renumbering, undo and replay results. At milestones link the fixed-population ablations,
signed bits lost, changed distributions and coverage per read and overall. -->
<!-- Can changing only a relationship (words, values and parameters fixed) demonstrate the effect? Name the test. -->

## Missing, ambiguous or exhausted
<!-- Resource correctness. Compare admission and work at unchanged limits against the base.
Include worst cases, scratch, exact and one-short bounds, cancellation, rollback and replay.
Which dependencies were checked once? Which repeated witnesses still contribute? -->
<!-- Apply docs/architecture/guardian.md#evidence-integrity. Which typed outcome reaches the next
consumer? What justifies commitment? For a reproduced defect, link the regression and its control. -->

## Behaviour against the base
<!-- Declare the affected scope. Give exact parity evidence against the PR base for equivalent
and unaffected behaviour, including deterministic replay. For semantic changes name the new
information, controlling edge, deletion and expected direction. Report relevant and irrelevant
interventions at fixed words and weights. Separate supplied fixtures from learned behaviour.
Give held-out quality, generalisation, cost and regressions, or list gaps. A comparison with
B2Y is a benchmark run from its archive tag, never a parity requirement. -->

## Which public QLM APIs were used?
<!-- Interface integrity. Give the separate finding, manifest, transitive dependency paths
and supported commands for acquisition, save, reload, edits and replay. -->

## What computational functionality exists outside QLM?
<!-- Computational authority. Give the separate finding. Trace the actual final prediction
and fitting decisions. Include a control where the top prediction stays fixed while
probabilities or witnesses change. Distinguish external evaluation and supplied choices. -->

## What learned state exists outside the checkpoint?
<!-- Trace all learned quantities to declared state. Explain cache reconstruction. -->

## Can the research application be deleted without losing inference?
<!-- Link clean runtime parity, dependency, intervention, warm and cold restoration receipts. -->

## Has any existing QLM mechanism been duplicated?
<!-- Report the shared implementation, any parallel paths and removal evidence. -->

## What public API gaps were discovered?
<!-- List missing contracts, Engine handoffs, exit tests and blocked claims. -->
