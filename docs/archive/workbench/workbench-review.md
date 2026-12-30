> Historical assessment from the preview programme. See the [current Workbench guide](../../workbench.md) for supported commands.

# QLM Workbench tooling review

See the [subsequent interactive audit](workbench-product-audit.md) for the packaged applications and the [verified preview](workbench-verification.md) for Research.

30 December 2026 · QLM `aac28890` · Read-only review of the existing tools. The
results below concern the baseline engine. They say nothing about whether
Foundation's proposed learner works.

**Start with one question in a notebook. Which relationship changed this
prediction, and what came back when it was restored?** The current CLI can
already supply a small example. The app loses information on the way to the
graph view. Fixing that display can proceed independently of Gate 0.

## What I reproduced

I used the [CLI example](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/docs/CLI.md#acquire-a-small-model-and-reopen-it) with
24 synthetic documents, eight explicit acquisition bounds and a one-token
request for `A x B y A`. The two occurrences of A had handles 1 and 9.
The reported path used query 9, source 1 and destination 3. Clicks on either
A need to refer to that occurrence in its run.

| Check | Observed result |
|---|---|
| Acquire and reopen | 3,342 trials, stop reason `local_exhaustion`. The two fresh CLI runs and the explicitly pinned run were byte-identical, including the header. |
| Inspect via JSON-RPC | `session.replay` returned true. Swift's `LocalTurn` digests for CLI and RPC matched after its usual exclusion of the RPC settings. Both yielded ID 2, text `x`. |
| Discover the model | The app's `CheckpointFolder.scan` returned zero entries for the folder containing the new model. The current CLI also failed to open the app's old bundled directory, reporting a database I/O error. |
| Inspect the same RPC answer in Swift | `RunRow` had four links. `LocalTurn` exposed a removable occurrence read. `ServedReply.frame` produced five nodes and zero edges. The inspector counts those edges as links. |
| Remove 1 → 3, then restore it | The path disappeared. The log probability of ID 2 changed from −0.5973932072010947 to −2.297714162759449. Undo restored every reported log probability, link and decision. Both edits replayed exactly. Provenance retained the two interventions. |

**Reopening and reacquiring are separate checks.** I ran the recipe again in
a different directory. The training text, request and trial ledger matched
byte for byte. The two checkpoint IDs differed (`b0172b21…` and `fba87875…`).
The receipt, CLI and RPC records matched after replacing only those IDs.
I did not establish the cause. Keep both original identities in comparisons.

The Swift app, NativeChecks and ServerChecks passed type checking. FaultChecks
passed. I exercised the Swift data types with a captured engine answer. I did
not run the packaged client, a live HTTP comparison, or a benchmark. This is
a development fixture and cannot establish generalisation or app parity.

## What to keep and change

| Area | Existing tool | Workbench action |
|---|---|---|
| Training | [CLI](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/docs/CLI.md) supports a fit plan, progress records and acquisition ledgers. [Models](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/Checkpoints.swift) infers convergence from old manifest fields. | Show the engine's plan, explicit limits, reported work, cancellation or failure, and the revision actually published. Distinguish a stopped search from a completed fit. Keep partial attempts visible without presenting them as saved models. |
| Inference | [Chat](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/EngineClient.swift) uses HTTP. [Models](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/Worker.swift) uses RPC. The latter expects a manifest and vocabulary file. The [release pin](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/preview.json) selects engine `ae6a160a`. | Keep engine-owned output and refusal handling. Start with an explicitly chosen model and verified revision. Retire manifest scanning and the old fixture together when the app changes engines. Avoid a compatibility loader. Use capability flags to disable unsupported actions. |
| Visualisation | [ServedChat](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/ServedChat.swift) passes an empty edge array to [Graph](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/Graph.swift). [TurnReads](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/TurnReads.swift) already distinguishes paths from available links. | Show all four reported links separately from the one path used. Preserve direction and handles. Say “unavailable” when evidence is missing. Show a zero only for a reported empty collection. Label the prediction position and distinguish it from later generated state. |
| Evaluation | [Release checks](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/tests/release/workbench.sh) use the old fixture. The [benchmark adapter](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/benchmarks/qlm_bench/lm.py) chooses generated tokens using NumPy in `generate`. | Keep the ideas of cold repeats, refusals and exact comparisons. Score sealed Rust outputs only. Exclude client-selected continuations from native evidence. Compare answer, distribution, witnesses, replay and work separately. |
| Notebooks | [Notebook](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/Session.swift) stores chat actions, display replies and an optional checkpoint. It omits the engine revision and original evidence. The app registers `.qlmpreview` in [Info.plist](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/apps/workbench/Info.plist). The [guide](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/docs/WORKBENCH.md) describes 0.1.0 and `.qlmwork`, while app sources specify 0.2.0. | Keep chats useful as transcripts. Preserve the original request, engine and model identities, resolved settings, raw observations and edits for an experiment. Re-running elsewhere creates a comparison. Keep annotations separate from model input. No tracked Jupyter notebooks were present. |

The existing [debt register](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/docs/architecture/status.md) already covers transcript
joining (DB-40), dual transports (DB-64) and the model format (DB-97). A chat
currently resubmits previous output as text. It cannot demonstrate persistent
session identity or survival of edits across turns.

Knotrail Workbench at `1b7ba514` offers useful interaction patterns. Learning
Lab compares revisions and shows gains and losses that endpoint comparisons
hide. Its Boolean histories cannot express pending or unknown outcomes. Its
ordinary graph viewer accepts 512 occurrences and 4,096 uses. Those are viewer
limits. They impose no bound on Foundation. Use QLM's public evidence for
model views and never open model storage through a second graph client.

## Earlier workbenches and notebooks

I inspected installed bundle metadata and resources, archived sources, and
research code and documentation. I did not launch the installed apps, restore
old worktrees or execute historical model code.

| Reference | Existing experience worth keeping |
|---|---|
| QLM Workbench Stable Preview, installed 0.2.0 build 17 | The installed worker record matches the tracked preview's engine and checkpoint pins. Use this app as the reference for the current Swift interface. |
| QLM Workbench Review, installed 0.7 build 15 | A separate bundle uses `.qlmwork` and includes model and milestone registries, story cases, benchmark adapters and graph editing. Its Python bridge is historical. |
| Archived `qlm-workbench`, 21 December | History & Compare already saved per-case traces and opened them offline. `RunArchive.swift` checks dataset, scorer, bridge, case identity and order before comparison. Preserve the ability to see improved, regressed, changed, uncovered and unscored cases separately. Playground had graph, attention and decision views. |
| Archived `qlm-del4-preview`, 21 December | Separate observe, generate, inspect and reset actions in a live CLI session. The guide warns that inspection could affect a later read. Prefer examining a sealed result without triggering further execution. |
| LARQL `universe-007/operation-studio/inspect.patch` and `workbench-api` | An experimental Swift change already addresses the empty graph. It maps reported read pointers to edges when both occurrence endpoints are unambiguous and offers bounded, read-only LQL queries. It covers reported reads, a different set from all editable links. Its trace API was experimental. |
| Knotrail Learning Lab and Interference Explorer | Step through gains and losses, select an unchanged control and see paired observations at a shared address. Keep paired evidence separate from a claim that one change caused the other. |
| LARQL Universe 007 notebooks | The graph notebooks demonstrate editing two edges and checking exact equality. Diamond and Mechanism walk through one question, an intervention and a control. Reuse that teaching sequence with QLM observations only. |

The archived sources are in `qlm-archive/worktree-salvage-2026-12-21`.
The LARQL examples are under `larql/research/computational-structure/universe-007`.
These are local references outside the QLM checkout.

**Reuse the existing inspector and comparison workflows first.** For the
fixture above, show four editable links, one reported read path and one
tested removal as three different facts. Let a reader reopen that comparison
offline. This gives a notebook its first useful experiment without restoring
the historical predictors or requiring another application.

## Two owners, one first demonstration

**Workbench can proceed now.** Use the captured example to test the inspector,
distinguish missing links from zero links, and display original, removed and
restored evidence side by side. Keep the same words and show both A handles.
The displayed prediction must come from the engine even when its explanation
is incomplete. Correct the guide alongside the app. No Gate 0 dependency.

**Foundation owns the public contract.** These are consumer requirements for
the working learner, with no request to change Gate 0 or preserve a particular
protocol.

| Need | Closest existing interface | Acceptance from a consumer |
|---|---|---|
| Open exactly the intended model | `PATH@REVISION`, `model.info`, HTTP capabilities | Open a selected revision without reading files inside it. Report verified engine and model identities, limits and supported operations. Reject a stale or unknown pin. |
| Explain a sealed answer | `run`, `graph.explain`, edit results | For two equal words expose the distinct uses, ordered dependencies, scope and revision. Identify which use supplied mass, what is pending or missing, and what changed after withdrawal. A replay must retain the correction history. |
| Follow learning and compare runs | `fit --plan`, progress and `acquire` ledger | Distinguish attempted, admitted, suspended and refused work. Show spent budgets and stop reasons. Reopen an acquired computation and identify the later use that depended on it. Include an unaffected control. |

The first demonstration should work from a saved engine result without a
running learner. A live rerun may be added through the public API. Workbench
never infers authority, selects a winner, rebuilds graph state or supplies a
missing prediction.

## Reproduce the baseline

Run from this revision in a fresh shell. The example uses the public CLI and
the existing synthetic development corpus recipe.

```sh
set -eu
bounded() { perl -e 'alarm 180; exec @ARGV' "$@"; }
bounded cargo build --locked -p qlm-cli
qlm=target/debug/qlm
d=$(mktemp -d)
for i in $(seq 1 12); do printf 'A x A x\nB y B y\n'; done > "$d/train"
bounded "$qlm" acquire "$d/train" "$d/model" "$d/trials" 2026-12-20T00:00:00Z \
  32 64 4096 10000 31 200 20 10000 > "$d/receipt"
id=$(plutil -extract checkpoint_id raw -o - "$d/receipt")
printf '%s\n' '{"prompt":"A x B y A","max_tokens":1,"distribution":true}' > "$d/request"
for run in first second; do
  bounded "$qlm" run "$d/model" --max-tokens 64 < "$d/request" > "$d/$run"
done
bounded "$qlm" run "$d/model@$id" --max-tokens 64 < "$d/request" > "$d/pinned"
cmp "$d/first" "$d/second"
cmp "$d/first" "$d/pinned"
bounded "$qlm" rpc "$d/model" --max-tokens 64 > "$d/rpc" <<'RPC'
{"jsonrpc":"2.0","id":1,"method":"model.info"}
{"jsonrpc":"2.0","id":2,"method":"session.open","params":{"prompt":"A x B y A","max_tokens":1,"distribution":true}}
{"jsonrpc":"2.0","id":3,"method":"session.replay","params":{"session":1}}
RPC
echo "Captured the original and RPC answers in $d"
cat "$d/first" "$d/rpc"
```

Only for the above fixture, after checking the reported handles, pass the
following request to a new `qlm run` with the same model and budget.

```sh
bounded "$qlm" run "$d/model@$id" --max-tokens 64 > "$d/edited" <<'EDIT'
{"prompt":"A x B y A","max_tokens":1,"distribution":true,"edits":[{"distance":1,"changes":[{"source":1,"old":3,"new":null}]},{"distance":1,"changes":[{"source":1,"old":null,"new":3}]}]}
EDIT
```

Compare each intervention with the original distribution. The remaining
provenance difference after undo is expected.

To check the display without installing an app, continue in the same Bash
session on macOS with Xcode. This passes the original RPC answer through
the app's existing Swift types.

```sh
cat > "$d/main.swift" <<'SWIFT'
import Foundation
let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let data = try Data(contentsOf: root.appendingPathComponent("rpc"))
let lines = data.split(separator: 10)
let rpc = try JSONSerialization.jsonObject(with: lines[1]) as! [String: Any]
let result = rpc["result"] as! [String: Any]
let row = try RunRow(result["answer"] as! [String: Any])
let frame = try ServedReply.frame(row, turn: 0, words: nil, ms: 0)
print("Discovered models", CheckpointFolder.scan(root).count)
print("Engine links", row.links?.count as Any, "displayed edges", frame.edges.count)
SWIFT
(
  cd apps/workbench
  source ./sources.sh
  bounded swiftc -module-cache-path "$d/modules" -swift-version 5 \
    "${common[@]}" "$d/main.swift" -o "$d/inspect"
  bounded "$d/inspect" "$d"
)
```
