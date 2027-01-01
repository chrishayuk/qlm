# Local CLI

## Tokenization demos

Build with `cargo build --release --locked -p qlm-cli`, then run `target/release/qlm tokenization --help`. The [walkthrough](tokenization.md) includes exact commands and expected output. Use `demo` with a new path to fit the synthetic lesson or `inspect` with its path and explicit pin to read it again. `verify` refits a saved revision's stories and exits non-zero unless the stored evidence equals the refit. Every report carries `evidence`: `stated` when the stored evidence was read without a replay, `replayed` from `verify` alone. `sources` lists the five word and prompt sources, and with `--withdraw NAME` or `--restore NAME` publishes a new revision from the current one. Choose `--view text` for a tour or omit it for `qlm.tokenization.v1` JSON. The demo accepts 1–100,000 synthetic stories, 512 input bytes, a 96-byte single word and an optional 1–16 byte span. The invention probe generates at most 128 bytes.

Pass `--input -` to supply a JSON object with string fields `text`, `word` and optionally `withdraw` on stdin, up to 8 KiB. This preserves exact bytes if a launcher normalises arguments. A withdrawal creates new revisions in a new demo only. An unavailable key returns `unavailable`. Cancellation can leave a published intermediate revision. Use a new destination to repeat the demo.

## Default Foundation commands

Build with `cargo build --release --locked -p qlm-cli`. Every model command takes all four budgets. Maximum values are 10,000 total stories, 3,000,000 tokens, 1,024 draws and 4,096 returned witnesses. The token budget also covers reopening the model. Each generation request is additionally bounded to 65,536 input bytes and 4,096 prompt tokens plus draws combined.

```bash
q=target/release/qlm
folder=$(mktemp -d)
db=$folder/model.db
b=(--max-stories 10000 --max-tokens 3000000 --max-steps 32 --max-evidence 32)
"$q" fit "$db" --input examples/data/lesson.txt "${b[@]}"
"$q" info "$db" "${b[@]}"
"$q" run "$db" --prompt "Jo has a" --steps 0 --limit 4 "${b[@]}"
"$q" generate "$db" --prompt "Once upon a time" --steps 8 --seed 7 "${b[@]}"
"$q" chat "$db" --prompt "Jo has a" --steps 6 "${b[@]}"
"$q" evaluate "$db" --input examples/data/held.txt --suite foundation.next.v1 "${b[@]}"
"$q" catalogue
```

**Generate** passes the exact prompt to Foundation. The returned continuation excludes the prompt and the initial separating space. The small synthetic lesson teaches neither stories nor instructions. Try “Once upon a time” on a TinyStories checkpoint. Omit the seed for greedy decoding. Zero steps requests a next-word distribution. The unknown outcome stops generation.

**Chat** prints a replayable receipt for one turn. Save its original record string and digest to retain it across processes. The command does not remember prior requests. Optional `--history FILE` takes an ordered JSON array of at most 32 literal prior pairs with fields `user`, `assistant` (continuation), `checkpoint_id` and `sha256` (previous receipt). Each prior user message is followed by one ASCII space and its nonempty continuation, then one ASCII space before the next user message. An empty continuation leaves only the separator before the next message. With empty history the model receives the exact prompt. Each turn starts its own greedy or seeded draw sequence. There are no injected role markers or instruction tuning. A supplied transcript is context. Verify each saved receipt before claiming reproducibility. Neither operation changes knowledge.

Files use UTF-8, one story per line. For multi-line stories pass `--format nul` with no trailing separator. File budget is 32 MiB. Use trusted local files and a single writer. Train a new path on at least 100 stories in multiples of 20. Append in multiples of 20. Retain the file and every companion pack. Model paths reserve the final @ for a lowercase revision pin.

```bash
pin=$("$q" info "$db" "${b[@]}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["pin"])')
"$q" append "$db@$pin" --input examples/data/append.txt "${b[@]}"
"$q" info "$db@$pin" "${b[@]}"
```

The pinned parent remains readable. Stale writes fail. Use `authority PATH@PIN --enabled false` on the latest revision for the first joint and dependent extension, then enable again using the new pin. An interrupted command may already have published. Reopen and inspect the head before retrying.

The catalogue includes historical definitions and reference scores. Only entries with `executable=true` may run in this worker. The current next-word suite returns aggregate and per-story target results in one pass. Do not substitute it for legacy scorers.

See [capture and verification](telemetry.md), [serving](serving.md) and [public API](api.md).

For a catalogue entry marked `pinned_jsonl`, pass the suite ID and the original file via `--input`. See [the external panel and replay examples](runtime-wave2.md). A saved full report carries the ordered prompts and answers needed for offline comparison. A single-case comparison needs the original file.

## Embedded panels

Use the model and limits from the lesson above. No external files or historical model loaders are needed. Omit `--case-id` for the complete selected panel. Discover entries with `executable=true` and `input="embedded"`. A panel needs a story budget covering both reopening and the selected case count, plus the listed per-request draw budget.

```bash
"$q" evaluate "$db" --suite foundation.lt.v1 --case-id LT-001 "${b[@]}"
"$q" evaluate "$db" --suite foundation.cap.v1 "${b[@]}"
"$q" evaluate "$db" --suite foundation.arithmetic.v1 --case-id 1dc-8 "${b[@]}"
```

These are Foundation measurements on historical prompts. Differences in vocabulary, line boundaries and generation invalidate comparison with archived engine scores. The learner receives only the literal prompt. Rust checks the answer after public greedy execution. Keep the three archived suite IDs disabled.

| Protocol | Cases | Draws | Scoring |
|---|---:|---:|---|
| foundation.lt.v1 | 82 | 24 | First non-stop word in the first eight words against the frozen v0.2 key. A second verdict tests the phrase prefix with number aliases. |
| foundation.cap.v1 | 3 | 1 | Exact generated ID. Rank is one plus the count of strictly greater masses. An absent gold form leaves hit and rank null and excludes that case from accuracy. |
| foundation.arithmetic.v1 | 1,000 | 1 | The ten original 100-item slices use exact decimal continuation after the separating space. An absent gold form counts as a miss. |

LT uses lowercase runs of ASCII letters or digits for scoring. Known means the key occurs as such a word in some non-UNK form. The entire continuation is returned even when only the first eight words enter the verdict. Two judged and ten graph-intervention items are excluded. The archived candidate choice requires a sentence boundary symbol absent from Foundation. The other panels require a literal known form. Arithmetic keeps the question, newline and Answer prompt exactly. It does not expand numbers, translate digits or discard unknown answers.

The report includes the checkpoint, ordered vocabulary, source fixture digest, protocol, selection digest, report fingerprint and each exact prompt, first row pin, actual continuation, stop reason and verdict. Check summary.known and summary.scored before reading accuracy. Zero scored gives null accuracy. Use the same pinned model with `run --steps 0` on a case prompt to inspect the first distribution. Pair only reports with matching protocol, vocabulary, fixture and selected cases. The paired change refers to the primary hit. Unscored rows stay separate. The same_row flag compares only the first distribution. For cancellation use stdio RPC. PROFILE capture records progress after each case in the final observation.

Fixtures in `benchmarks/wave1` include source digests. To check provenance offline where the original sources are available, run `python3 scripts/qualify/extract_wave1.py ARCHIVE BENCH_RUN_20261221 NEW_DIRECTORY` and compare the output with the tracked fixtures. The extractor reads prompts and answer keys, never model outputs.
