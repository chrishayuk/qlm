# Which acquired operation controls the next address?

This branch contains a bounded research experiment. The production engine at `cc64c8f0f0626f469a7e8a3ff917e1cc66581ee0` refuses memory access through ordinary invocation. Nothing on this branch changes its crates or format. The replay script applies the experimental source in `replay/wake.patch` to an isolated export. The Rust implementation uses the existing graph, composed observation and prediction session, reaction order, invocation library and program executor. The wrappers run the executable and check results. There is no training step.

## Decisive paired observation

Start with `B holds D . A holds B . final A holds`. Both graphs have the same acquired program library, prior counts, projection, scope, pair format, continuations and readout. One edge selects the first acquired program. The query is A. Arrivals are ordered pairs, supplied as ordinary later observations.

| Opening binding | First demand | After D F | After B G | After F A G C |
|---|---|---|---|---|
| graph.tree_root | D | F | F | A |
| graph.successor | B | B | G | C |

Restoring the reference to graph.tree_root restores the exact manifest and the full capture. With the **first** B changed to C, the two openings settle on B. Both predict C after the same arrivals. The first program still does more work. With the original facts, switching missing-source behaviour from stop to refusal blocks the transitive walk. The single read preserves the scores and costs but changes the identity of the binding at every prefix.

One extra pair can matter even when the pending address stays fixed. In the single-read variant D F leaves the B wait alone. Replacing D F with D H makes a later F A inadmissible. Introducing another active G can give an ambiguous source. This is a test of conditional dependence. A quiet intermediate observation cannot justify deleting a dependency.

## Reproduce without acquisition

Use a local checkout of this research branch with the pinned base commit present, Rust 1.101, locked dependencies cached, Python 3 for orchestration, Git and standard Unix tools. Run from the repository root. The replay script prints the fresh build directory and preserves it. Use its absolute path for `build` in the next commands.

```sh
kit="$PWD/research/foundation-20261225"
(cd "$kit" && shasum -a 256 -c artifact.sha256) || exit 1
e=$(mktemp -d)
unzip -q "$kit/identity-cc64.zip" -d "$e"
cp -R "$kit/program" "$kit/long.sha256" "$e/"
git apply --stat "$e/replay/wake.patch"
sh "$e/replay/replay.sh"
build=/absolute/path/printed/by/replay
exe="$build/target/debug/qlm-observe"
sh "$e/program/check.sh" "$exe" "$build/program-audit"
sh "$e/replay/long.sh" "$exe" "$build/long-audit"
(cd "$build/long-audit" && shasum -a 256 -c "$e/long.sha256")
```

The [Rust fixture writer](program/change_operation.rs) operates only on public frozen inputs. Its outputs identify the writer revision, fixture source and parent checkpoint. Simply serialising the historical config under a different writer changed its provenance. The derivative control therefore has its own identity. Every restored derivative must equal its own control, and the control must reproduce the original predictions, costs, demand and visible graph field. Full witness equality is required for same-model replay. The [declared checks](program/operations.py) require the specific identity change when only the absence policy changes.

A direct inspection after the first arrival uses the same executable.

```sh
printf '%s\n' 'B holds D . A holds B . final A holds D F' |
  "$exe" --witness --inspect 4096 1024 "$e/replay/relative-61699/serial" 24
```

The [verified archive](identity-cc64.zip) bundles the source overlay, Rust and Python checks, individual manifest and vocabulary files and recorded results. The same frozen library occurs in 135 fixtures. Bundling those inputs preserves their exact identities without adding hundreds of thousands of lines to the source tree. The [file list](replay.sha256) pins each entry inside the archive. The archive contains no executable binary or model arrays.

## What was controlled

* The first replay runs 43 Rust tests twice with the original records, including the stock 64-address MIGRATE-026 negative control. It also checks the projection interface on nine existing read-only names over seven program identities. Of 198 requests, 139 completed and 59 refused. The registered prefixes include 3,152 fresh restarts and 40,976 score words for the anchored contracts.
* The program sweep uses 210 ordered choices of A, B and D across three layouts, plus one example each of direct payload, join and conditional continuation. All 633 groups changed predictions under the reference substitution and converged under the control edit. The sweep made 9,495 calls including 2,532 cold continuations and 1,266 expected refusals. The [additional eight cases](program/controls.py) include the ambiguous key, the missing key, an actual fixed point and a two-node cycle.
* All 5,040 bijections of the seven entity labels preserved the paired causal outcome, the irrelevant self-loop control, the storage permutation and the restarts at two demands. These are 42 distinct ordered answer pairs replicated under different labels. Last-step work, read bound and retained peak were (14, 4,842, 187) and (10, 3,951, 187) throughout the two respective arms. These counters are not end-to-end measurements. A 720-case subset checks inverse order and a supplied, label-dependent condition. It waited 619 times and ended its wait 101 times.
* The longer paired identity study separates the two possible observations in 2,520 assignments. It includes 5,040 cold continuations and 5,040 wrong-key refusals. The older visible graph field omits token IDs. Use full ordered captures. The optional new witness includes sparse state and token order. It uses local diagnostic encodings and cannot establish runtime or backend compatibility.
* See the experiment notes in `replay/README.md` for graph wiring, fork and join, delayed predicates, revision intervention, historical controls, and checked refusals. See [the boundary audit](boundaries.md) for the separate production obligations.

## Limits and ownership

The library was acquired earlier. The call graph, opening token and offsets, predicate role, input/output projection, pair visibility, uniqueness, delivery, absence policy, condition, prior counts and readout are **supplied**. This experiment establishes that declarations change execution. It does not establish that those declarations have been learned. The tests assume one opening, a closed vocabulary, at most 24 observations, two to six calls and the registered per-call and work limits. At the current program bound four links can refuse. Neither a successful wait nor room for another pair guarantees an answer. The graph-only case contains no persisted tensor arrays. The research language session constructs an in-memory base from counts. It does not replace a delivered language checkpoint.

There is no independent execution service or model permission in the mainline engine as a consequence of this experiment. Engine owns removal of this overlay. Keep it outside production until the model and activation contract is reviewed, checked execution and versioned references admit the same guarantees, frame lifetimes and resource limits hold under general demand, and independent tests show exact equivalence or explicitly approved semantic change. Deterministic cold reconstruction here replays the observations. It never trusts a serialized intermediate answer.
