# Local CLI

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
