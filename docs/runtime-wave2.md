# Investigating a saved prediction

Use `qlm catalogue` for the executable subset and `model.info` for versioned capabilities. The examples below use the public CLI and a new directory on macOS or Linux. Run from the repository root after `make cli`.

## Learning and cost

```bash
q=target/release/qlm
folder=$(mktemp -d)
python3 -B scripts/qualify/learning_cost.py "$q" "$folder/study" --format lines \
  examples/data/held.txt examples/data/lesson.txt examples/data/append.txt
cat "$folder/study/study.json"
```

Supply an initial population followed by **new stories only**. Each fit or append runs separately from evaluation. The driver records the worker digest, ordered cumulative and consumed inputs, parent and resulting pins, budgets and held file digest. The driver rejects changing files and discontinuous parents. Each operation has process wall time, child CPU seconds, peak resident bytes and Runtime counters. Milestones are elapsed from operation start. They do not isolate discovery time. A failed process leaves the outputs and cost record for inspection when available. Check the head before any retry.

Use `Runner::execute` in Rust, `model.call(method, **params)` in Python, stdio RPC, or `qlm call` with a JSON object file. Read the inner `result`. HTTP continues to serve inference. The following example compares a revision to its parent in the same repository. Outcome zero is the unknown bucket.

```bash
b=(--max-stories 10000 --max-tokens 3000000 --max-steps 32 --max-evidence 32)
python3 -B - "$folder/study" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
def result(name):
    return json.loads((p / (name + '.json')).read_text())['result']
original, current = result('0-fit'), result('1-fit')
(p / 'pin').write_text(current['pin'])
report = result('1-evaluate')
line, slot = report['positions'][0][0][:2]
docs = pathlib.Path('examples/data/held.txt').read_text().splitlines()
(p / 'location.json').write_text(json.dumps(dict(report=report, stories=docs,
    story=0, line=line, slot=slot, offset=0, limit=32)))
(p / 'pair.json').write_text(json.dumps(dict(previous_pin=original['pin'],
    prompt='Jo has a red Jo has a', outcome=0, limit=32)))
PY
db="$folder/study/model.db@$(cat "$folder/study/pin")"
"$q" call "$db" --method benchmark.position --params "$folder/study/location.json" "${b[@]}"
"$q" call "$db" --method experiment.evidence --params "$folder/study/pair.json" "${b[@]}"
```

| Method | Required input | Interpretation |
|---|---|---|
| `model.resources` | Empty object | Current database length plus the sum of Knotrail pack lengths. Compare successive whole-repository snapshots for growth. All revisions share storage. Excludes temporary journals and filesystem allocation overhead. |
| `model.learning` | Empty object | Foundation's policy, offers, gains, checked extensions, candidate counts and active extension count. Qualification, standing and actual invocation are separate. Missing producer measurements such as reuse, qualification attempts and isolated discovery time are null. |
| `benchmark.curve` | `points` containing 2–32 pairs of `report` and `learning`, strictly increasing training sizes | Checks fingerprints, pins, engine, version, protocol, vocabulary and matched evaluation positions. Reports gross saved and lost bits, net held bits per additional training story and transitions into or out of full top-1 credit. Fractional ties remain in panel metrics. Reports alone cannot prove a training lineage. |
| `benchmark.position` | Original `foundation.next.v1` report and ordered story strings with coordinate and evidence page | Requires the report pin. Zero-based story and physical LF line, zero-based form slot starting at 1 for scored positions. Foundation supplies the span. The response separates the exact prior context and whitespace separator, with half-open UTF-8 target offsets, surface, ID, unknown flag, bucket mass, credits and prediction. Runtime verifies the ordered population digest, rescores the selected story and checks target loss against the live prediction. Only that story is re-evaluated. |
| `experiment.evidence` | Previous pin, literal prompt, outcome ID and witness limit | Requires explicit pins and equal ordered forms. Each side includes distribution, ranking, row pin and evidence with policy, allocation, pooling, qualifications and competitors as supplied. A positive mass delta favours the right revision. |

For two separate repositories use `right.evidence(&mut left, prompt, outcome, limit, stop)` in Rust. The ordered addresses, scope, definition, target and outcome identify candidate matches. Repeated witnesses remain separate. Equal historical coordinates alone cannot establish retention. Identical prompt occurrences can be checked directly. If either side exceeds the requested evidence bound, `truncated` is true and `matched_uses` is null. Use the pinned prediction pages to inspect further. Report fingerprints detect accidental edits. Re-execute to verify untrusted results.

A scored position can exceed the prediction limit of 4,096 context tokens. In that case inspection refuses to shorten the prefix. The story and its digest remain intact. Archive the original bytes with the report, including tabs, CRLF and blank lines.

Measure storage in a stable directory with a single writer. The selected pin can be historical. The reported head identifies the current repository snapshot. A second head read detects a concurrent head change but cannot detect path substitution. Keep the database and packs together and avoid replacing paths during a measurement.

A paired observation cannot establish which change caused a gain or loss. The existing authority control changes the joint computation and its dependent extension together. No individual-use intervention is available. Pre-payload selection remains unavailable until a producer emits a sequenced reference before dereferencing it and links that event to the later read. Matching outputs cannot substitute for that event.

## Five external panels

The [manifest](../benchmarks/wave2/prefix.json) lists bAbI, SVAMP, LAMBADA, PrOntoQA and ARC-Easy, the expected filenames, byte digests, counts and step limits. The original December 21 JSONL inputs are supplied separately by the caller. The worker accepts at most 1 MiB per fixture. To run one bAbI case with the example model, set `ITEMS` to that directory.

```bash
"$q" evaluate "$db" --suite foundation.babi.prefix.v1 --input "$ITEMS/babi.jsonl" --case-id 5 "${b[@]}"
python3 -B scripts/qualify/prefix_panels.py "$q" "$ITEMS" "$folder/panels" "$db"
```

These protocols measure a new greedy answer-prefix diagnostic. Keep historical likelihood, restricted choice and task-specific scores separate. The model receives the exact context. The scorer takes the reference from the original answer, continuation or keyed option and removes one leading ASCII space if present. Numeric keys use their parsed JSON number spelling. Success requires the complete answer at the start of the continuation followed by a space or its end. All cases enter the denominator. `known` requires every space-separated reference form in the nonzero vocabulary. `within_budget` adds the step limit. Neither establishes that the learner will select the answer.

Inspect `reason` for an absent form, step budget, unknown stop or different continuation. Reopen a case by its ID and replay the reported prompt at its pin. Compare full saved reports through `benchmark.compare` with `left` and `right`. The ordered case, prompt and answer digest enables offline verification. Single-case comparisons also require `fixture` containing the original JSONL text. Saved reports can contain sensitive prompts and answers. Keep them with the experiment.
