> Historical assessment from the preview programme. See the [current Workbench guide](../../workbench.md) for supported commands.

# QLM Workbench product architecture

30 December 2026 · Proposal informed by the [parity matrix](workbench-parity.md)
and [shared integration plan](workbench-integration.md).

The first screen should make it possible to reopen yesterday's model,
inspect a mistake and reproduce it. The same selected prediction should
survive moving between a scorecard, its graph and an experiment. Performance
is measured against a declared population. Explanation follows actual uses.
Learning efficiency compares cumulative cost at equivalent attained quality.

## Boundaries

* Foundation owns learning, graph semantics, predictions, evidence and
  counterfactual behaviour. Knotrail is infrastructure behind that boundary.
* Runtime owns supported public interfaces, packaging of engine operations,
  metrics and benchmarking contracts. Supply a CLI and deterministic fixtures
  independently of Workbench.
* Workbench owns native SwiftUI navigation, model selection, controls, file
  choices, observations, visualisation, reporting and notes. It calls the
  supported CLI as a child process. No model files are parsed. An experiment
  is an immutable record of public requests and responses plus editable
  annotations. Replaying uses a user-selected, verified model. Opening a
  recording cannot launch programs or follow its filesystem paths.

## Workspaces and phases

| Phase | Visible outcome | Exit test |
|---|---|---|
| 0 · Inventory | Version matrix, recovered measurements and gaps | Separate successful GUI actions, implemented paths, reference results and registered tasks. |
| 1 · Models, Playground and Graph | Discover through public identity checks. Show ranked distributions, generated IDs and individual occurrence links. | Cold-load a pinned model and reproduce the CLI row. Distinguish editable structure, active paths and unavailable evidence. |
| 2 · Experiments | Save a prediction, withdrawal, unrelated link control, undo and notes. Reopen without model access. | Preserve raw rows and verify the pinned rerun including every log probability, witness and edit. |
| 3 · Training | Select a prepared TinyStories training sample, see budgets and attempts, publish, quit and reopen. | Baseline development demonstration first. Separately repeat on the real experimental learner only when Runtime supports it. |
| 4 · Evaluation | Batch prefixes and gold, matched checkpoint comparisons, drill-down and replay. Then restore each suite in the parity matrix. | Keep diagnostic and historical scores separate. Refuse mismatched protocols and missing coverage. Verify restricted and unrestricted predictions independently. |
| 5 · History | Timeline, acquisition, retention, interference, curves, transfer and efficiency, including unsuccessful runs. | Compare intermediate revisions and endpoints. Link every change to a recorded case or explicitly mark evidence absent. |
| 6 · Scientific notebooks | Replay experiments 1 and 2 and export their controls | Track reach, re-use and net savings separately with a matched scratch comparator. |

**Initial delivery.** Ship a separately identified development package of
the SwiftUI Workbench so existing installations and histories remain untouched.
Use shared engine rows and display types. Retain the existing released
preview build for its documented workflows until the parity matrix passes.
The research package does not link that preview's old model loader or worker.
Remove the separate development build configuration when the replacement
passes the retained workflows and Runtime supplies the supported learner.
No compatibility loader or automatic substitution.

**Resource contract.** Bound input, trials, engine runtime, history and output.
Use atomic record writes, unique training destinations, explicit refusal and
cancellation. Keep raw evidence and its completeness visible. Storage, memory
and timing must name their scope. Path selection, plots and tabular aggregates
must never affect inference. New interfaces enter through the shared
integration fixtures before becoming selectable.
