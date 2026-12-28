# Engine handoff for v0.7

Research is paused at the [public API boundary](principles.md#public-api-and-computational-authority).
Engine owns the following four requirements. Use the shared acquisition, selection,
checkpoint and execution contracts. Keep the API independent of this workload. Each
requirement remains open until there is evidence on the integrated revision.

| Required public capability | Existing route to examine | Acceptance evidence |
|---|---|---|
| Acquire and save in Rust | `qlm_api::acquisition` and the writer behind `qlm acquire` | A fresh external Rust consumer with only `qlm-api` for model access can acquire, save, open and run a complete native checkpoint. QLM supplies truthful producer metadata. No direct internal types or private writer imports. |
| Inspect before save | The frozen acquisition result and `qlm_api::Engine::run` | Run identical requests before writing and after cold reload. Compare output IDs, vocabulary, every probability including residual and END, decision and dependency witnesses exactly. Report separately any file metadata created by saving. Aggregate loss is insufficient. |
| Learn contributions of independent programs | Existing executable capability references, selection and composition | Acquire A and B independently. Verify each standalone and preserve its identity. With both fixed, vary only observed outcomes. QLM learns and saves their probabilistic combination and all predictive state. No caller-supplied mixture weights, selection or final blending. |
| Invalidate and restore prepared execution | Public edits, dependency evidence and replay backed by Knotrail | Demonstrate which prepared plan actually ran. Change one responsible relationship at a time, compare warm execution with a fresh run of the same edit, check an unrelated control and reject stale edits. Restore exact distribution and dependencies while retaining edit history. Measure work and show plans rebuild from declared state. |

## Reproducible observations and probes

Use a fresh directory. This command only exports deterministic UTF-8 observations and
public JSONL requests. The filenames are for test orchestration. Pass only the document
contents and explicit resource limits to acquisition.

```sh
work=$(mktemp -d)
python3 -B scripts/architecture/occurrence_control.py --fixtures "$work/panel"
cargo build --locked --release -p qlm-cli
cli=target/release/qlm
"$cli" acquire "$work/panel/observations-3.txt" "$work/model" "$work/ledger" \
    2026-12-27T19:30:00Z 128 32 4096 50000 8 1200 16 65536
"$cli" run "$work/model" < "$work/panel/requests.jsonl"
python3 -B scripts/architecture/occurrence_control.py "$cli"
```

The five populations share 80 prefixes and the same word counts per population.
In observations-4 the first candidate always wins. In observations-0 the second
always wins. Use these disjoint acquisition jobs for the standalone A and B controls.
The three intermediate populations change the first candidate's frequency to 1/4,
1/2 and 3/4. Use each as separate relative evidence with the same two programs.
These are observations for Engine qualification, never a program definition or an
input weight. Do not supply the address, role, answer, or correct program identity.

There are 20 requests. The two unfamiliar words appear in both orders, at five gaps
including distances beyond training, under familiar and renamed cues. Report conditional
share and total candidate mass per cue separately. Compare full rows even when the
preferred word agrees. The current CI control fits the three intermediate populations
directly as bounded occurrence policies. It cannot demonstrate independent program
acquisition or satisfy the future mixture requirement.

## Release from the research hold

Before resuming dependent research, verify all four contracts on integrated QLM.
The external consumer may use transport and test utilities. Every model-facing Rust
path must enter through `qlm-api`. Keep the [two Guardian findings](guardian.md#computational-authority)
separate. To qualify v0.7, retain the following receipts at the same revision.

- Independent acquisition logs and standalone responses for two executable programs.
- Native probabilistic acquisition from observations, including negative controls.
- A complete native checkpoint with no external learned state.
- Exact pre-save and post-reload distribution agreement.
- Exact computational dependency agreement, including distinct occurrence witnesses.
- Causal removal or redirection of each contributor, restoration and deterministic replay.
- Execution by the standard runtime with only the checkpoint and new requests available.
  Exclude the application, training corpus and derived caches.
- Independent Guardian assessment of the exact head and reproduction of the controls.

A missing capability stays with Engine. Historical v0.4–v0.6 experiments remain
external references. No new learner, application-owned model, or corpus expansion
is part of this handoff.
