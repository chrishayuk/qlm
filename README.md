# QLM

**QLM is an experimental, non-neural, graph-native language learner built on Knotrail.** It learns which relationships between observations help predict a word. A qualified computation becomes an operand for the next search. You can reopen a saved revision, inspect the observations that contributed to a prediction and withdraw a computation to see what changes.

The research question is whether learning a computational vocabulary can make future learning more capable or less expensive. The current learner searches a small supplied relational vocabulary. On TinyStories its three-address model behaves like an interpolated four-gram with distinct input identities.

## Which learner should I try?

| | Foundation · default (`qlm-foundation/2`) | Lexical · selected separately |
| --- | --- | --- |
| Question | Which earlier word relationships predict the next word? | Which overlapping spellings help predict the next byte? |
| Output | Pinned vocabulary and an unknown outcome | UTF-8 bytes and an explicit story stop |
| Inspect | Address uses, allocation and dependencies | Byte ranges, shared identities, span evidence and proposal sources |
| Try it | CLI, Python, RPC, HTTP and Workbench | Rust API, CLI demo and Workbench Tokenization lab |

Both reopen a pinned Knotrail revision. Each experiment uses one repository. The lexical candidate is a separate experiment with its own graph definition. Existing checkpoints and the default learner keep their original behaviour.

## Watch a vocabulary emerge

Try a new spelling and withdraw a learned prefix. The [tokenization guide](docs/tokenization.md) explains the decisions and includes a six-step training tour. This example cycles ten synthetic stories, then checks all 257 probabilities at the prefix `un` after restoration.

**Research status.** The `qlm-lexical` spans improve complete-text scores over disabling them, but the current filter also retains chance patterns. On four independent fits its one-bit screen scored slightly better than using every recorded span (235 of 400 held-out stories). A stricter screen that removes the chance patterns scored no better than using no spans. See the [null controls and replay results](docs/lexical-qualification.md) before interpreting the demo. Every build includes the lexical model. The default engine remains `qlm-foundation/2`.

```bash
cargo run --quiet --locked --release -p qlm-cli -- \
  tokenization demo "$(mktemp -d)/lexical.db" --stories 100 \
  --text unhappiness --word flibberwock --withdraw un --view text
```

## How the pieces fit

Applications go through `qlm-api`. Foundation owns the language model and calls the `qlm-lexical` crate for lossless observations, overlapping spans and open spelling. Knotrail Learn supplies pinned replay and paired measurements. Knotrail Core stores the authoritative graph and its revisions. See the [architecture and ownership boundaries](docs/architecture.md).

## Try the default learner locally

From a checkout with stable Rust, Python 3.11 or later and a native build toolchain, run this Bash example. The small synthetic lesson exercises the interfaces without a corpus download. Each command is a new process. The saved revision is the input to the next command.

```bash
cargo build --locked --release -p qlm-cli
bin=target/release/qlm
db="$(mktemp -d)/lesson.db"
limits=(--max-stories 10000 --max-tokens 3000000 --max-steps 32 --max-evidence 32)
"$bin" fit "$db" --input examples/data/lesson.txt "${limits[@]}"
"$bin" run "$db" --prompt 'Jo has a' --steps 0 --limit 4 "${limits[@]}"
"$bin" run "$db" --prompt 'Jo has a' --steps 6 "${limits[@]}"
"$bin" evaluate "$db" --input examples/data/held.txt "${limits[@]}"
parent=$("$bin" info "$db" "${limits[@]}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["pin"])')
"$bin" append "$db@$parent" --input examples/data/append.txt "${limits[@]}"
"$bin" info "$db@$parent" "${limits[@]}"
```

The output contains a full distribution over ordered forms. Follow `result.evidence.items` from a vote to its address uses and target position. Use `authority` on a pinned model to withdraw the first joint computation and its dependents. See [evidence and restoration](docs/inspection.md).

## Python and Workbench

Install the local wheel following [Python](docs/python.md). In the original shell, use the saved model.

```bash
.venv/bin/python - "$db" <<'PY'
import qlm, sys
limits = dict(max_stories=10000, max_tokens=3000000, max_steps=32, max_evidence=32)
model = qlm.load(sys.argv[1], limits=limits)
row = model.predict("Jo has a", evidence_limit=4)["result"]
print([(row["forms"][i], row["mass"][i]) for i in row["ranked"][:5]])
PY
```

The [native Workbench](docs/workbench.md) is the place to inspect a prediction, compare revisions and run experiments. Use a build matched to the Runtime contract. Run the [three notebooks](apps/workbench/notebooks/) to follow continued learning, a withdrawal and a computation dependency.

## Inspect and compare

Choose **Complete text** to continue the literal prompt. **Chat** supplies prior turns as context. Neither mode trains the model. Save the turn to inspect a draw later against the original revision.

Run `target/release/qlm catalogue` to see 131 entries. Nine have a Foundation runner. The checkout includes the lesson for next-word evaluation and three embedded panels. Five other [diagnostics](docs/benchmarks.md#executable-catalogue) require separately supplied datasets. Historical definitions retain their original semantics.

Use [pinned positions and evidence](docs/runtime-wave2.md) to reopen an evaluation failure, compare distributions and inspect admitted observations. The same guide runs a two-revision learning curve with wall time, peak memory and storage including companion packs. See the [capability register](docs/roadmap.md) for gaps.

## Results and limits

With 10,000 training stories, the default learner scored **13.2585** perplexity on 16,261 targets and **12.8184** on a second 14,026-target panel. These are fixed-vocabulary results. The model can distinguish unfamiliar input forms but emits only individually known forms and a pooled unknown. It stops generation on unknown. It cannot freely express numbers or resolve arbitrary dependencies. The [benchmark protocol](docs/benchmarks.md) explains the denominator and why these scores should not be ranked against open-vocabulary headline numbers.

## Explore

- [Architecture](docs/architecture.md), [learning](docs/learning.md), [model format](docs/model.md)
- [Training and TinyStories](docs/training.md), [inference](docs/inference.md), [inspection](docs/inspection.md)
- [CLI](docs/cli.md), [Rust API](docs/api.md), [local serving](docs/serving.md), [telemetry](docs/telemetry.md), [Python](docs/python.md), [Workbench](docs/workbench.md)
- [Research findings](docs/research.md), [roadmap](docs/roadmap.md), [scientific archive](docs/archive/README.md)
- [Engineering guidelines](AGENTS.md) and [license](LICENSE)
