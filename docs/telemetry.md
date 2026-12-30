# Observing Foundation through Runtime

The five capture levels observe the same model operation. Foundation owns all forms, qualification, addressing, ranked IDs, masses, draws and position scores. Runtime never infers a missing use or a rejected witness. Knotrail supplies the ordered revision and its dependency identities through Foundation. The current production learner uses ordered graph reads and postings. No compute-session trace is invented for operations that never ran in a compute session.

## Capture and replay

After the [CLI lesson](cli.md), save a bounded prediction trace.

```bash
capture='{"level":"RESEARCH","experiment":"lesson","request":"draw-1","max_events":128,"max_bytes":1048576,"every":1}'
"$q" generate "$db" --prompt 'Jo has a' --steps 6 --seed 7 --limit 4 --capture "$capture" --trace "$folder/trace.json" "${b[@]}"
python3 - "$folder" <<'PY'
from pathlib import Path
import json, sys
d = Path(sys.argv[1])
params = dict(prompt="Jo has a",steps=6,seed=7,evidence_offset=0,evidence_limit=4)
trace = json.loads((d/"trace.json").read_bytes())
(d/"replay.json").write_text(json.dumps(dict(input=params,telemetry=trace)))
PY
"$q" call "$db" --method observation.verify --params "$folder/replay.json" "${b[@]}"
```

The same capture object is optional in public Rust execute, train and publish calls, Python keyword arguments, HTTP run and RPC params. Workbench should retain the literal receipt, revision and request including whitespace. Require a matching request ID before displaying asynchronous results.

| Level | Available evidence |
|---|---|
| OFF or omitted | No observer clock, event list or fingerprints. Ordinary Foundation output still includes its requested evidence. |
| SUMMARY | Pin, parent on edits, request and result digests, operation elapsed time, page counts, inspected rows and counts where supplied |
| PROFILE | Runtime operation span referenced to the envelope clock and Foundation progress records, including direction, search work and publication when supplied |
| TRACE | Initial distribution, ordered draws, computation stages, ordered witness page, teacher-forced positions, authority transition or replay links |
| RESEARCH | Adds saved policy, qualification gains, competing offers and dependencies exposed by Foundation |

The `qlm.observation.v1` envelope correlates events by engine and version, pin, experiment and request. Choose a unique pair of caller IDs, each 1–128 bytes. An observation names the operation and captures its original input and result SHA-256 digests. A per-event sequence is unique only within that envelope. Preserve observation position, definition and qualification, prompt slot, source scope, story, physical line, ordered uses and target slot. A page index has no independent meaning. The initial distribution belongs to the exact prompt. Per-draw inspection requires experiment.step and its verified row pin.

For workers advertising `capabilities.evidence_version = 2`, `work.matched` counts all matching witnesses, `work.admitted` counts those used by allocation and `work.excluded` counts the rest. The top-level telemetry field `matched` counts matching **events**. Each witness has a Boolean `admitted` and each stage reports all three counts. The direct rule can exclude local evidence even when a joint rule admits it. The counts cover all matches before paging and event filtering. Recreate sealed observations with this worker to include the new fields. Old result digests do not attest to them.

Use optional `kinds` to select span, progress, distribution, draw, computation, witness, qualification, position, intervention or replay. An optional numeric `outcome` selects one distribution entry and matching items, draws and positions. It filters the returned witness page. It cannot search other pages. The optional zero-based `story` selects evaluation positions only. Stage probabilities are for the explicitly returned leader at each stage. When that ID changes, do not subtract those numbers to measure one candidate's contribution.

Set positive max_events up to 8,192, max_bytes up to 8 MiB and every at least 1. Every Nth matching event is kept starting at zero. The byte budget charges compact event JSON plus a separator. Envelope, operation result, transient encoding and client storage are outside that limit. Sampling omissions and truncation are separate. Once the first selected event cannot fit, subsequent selected events are dropped and counted. Capture never truncates scientific output. Keep the original telemetry object to replay read operations against the same input and pin. Verification recomputes the whole result and retained events excluding elapsed time. Mutating calls cannot be replayed as reads.

CLI trace files are private, create-new, one envelope per completed call. The profiling example streams one bounded envelope per demand to JSONL and syncs the file at batch end. Cancellation returns a refusal, without a partial success receipt. Raw text and evidence can be sensitive. A disk error after publication cannot roll back a commit. Read the returned result and check the head before retrying.

## Comparing revisions and measuring learning

Use [the investigation methods](runtime-wave2.md) with their pinned inputs. A position response verifies the selected story, then exposes its prediction, target mass and scoring credit. An evidence pair compares two observations. If either page is incomplete, use the truncation flag and leave matched uses unavailable. A delta between revisions includes every difference in the fitted policies. Only the explicit authority experiment tests withdrawal of the joint computation together with its dependent extension.

For fit and append, captured `work.milestones` records elapsed time since the start of the operation. A discovery milestone includes earlier work. Use the learning-cost driver to separate fitting and evaluation processes. The model reports extension searches and qualification outcomes. Missing costs and reuse counts remain null. Use [the coverage register](roadmap.md) before interpreting absent measurements.

## Permanent regression and cost measurements

[Case 133](../scripts/qualify/case133/README.md) includes a frozen COMPOSE export and a separate Foundation 2 receipt. The original export records aggregate support. The Foundation 2 run supplies the source slots. The extension versus pair difference compares intermediate results. The measured withdrawal changes both the pair and its dependent extension. The executable benchmark catalogue advertises the current scorer separately. [Capture costs](observer-cost.md) record the earlier Foundation 1 experiment. Use the source hashes and run the measurements again when the learner changes. This keeps archived diagnostics and current capabilities distinct.

Current limits include no per-use edits, no automatic compensation measurement, no complete rejection log, no standalone target mass for every intermediate stage, no internal graph-operation timings and no stream of individual discoveries during a running call. Evaluate on the original ordered population. Pasting its last line into a new conversation can lose earlier local evidence.
