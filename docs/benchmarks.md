# Benchmark catalogue and validation

## Executable catalogue

Run `target/release/qlm catalogue` or call `benchmark.catalogue` for the machine-readable inventory. Of 131 definitions, 122 are reference entries without a runner. [Readiness](workbench-readiness.md) records the status and compatibility of each definition. Keep each scorer and denominator with the result.

| Protocol | Population | Acceptance rule |
|---|---|---|
| `foundation.next.v1` | Ordered stories | Teacher-forced bits per target, perplexity and fractional top-1/5/10 |
| `foundation.lt.v1` | 82 embedded prompts | First eligible word plus a separate phrase check |
| `foundation.cap.v1` | 3 embedded prompts | Exact generated ID among representable targets. No scored targets gives null accuracy |
| `foundation.arithmetic.v1` | 1,000 embedded prompts | Exact decimal continuation. Absent answers miss |
| `foundation.babi.prefix.v1` | 300 external cases | Greedy answer prefix within 2 draws |
| `foundation.svamp.prefix.v1` | 300 external cases | Greedy answer prefix within 1 draw |
| `foundation.lambada.prefix.v1` | 600 external cases | Greedy answer prefix within 2 draws |
| `foundation.prontoqa.prefix.v1` | 500 external cases | Greedy answer prefix within 1 draw |
| `foundation.arc_easy.prefix.v1` | 400 external cases | Greedy answer prefix within 18 draws |

The [embedded examples](cli.md#embedded-panels) run without a download. The five external entries require the exact UTF-8 JSONL files identified by the [manifest](../benchmarks/wave2/prefix.json). Follow the [qualification commands](runtime-wave2.md#five-external-panels) to run single cases, complete panels and paired comparisons. The original prompts remain distinct from archived execution protocols. The new tests do not reproduce restricted choice or likelihood ranking.

At 100, 1,000 and 10,000 stories, 197 of 2,100 reference answers were expressible within the vocabulary and draw budget. No answer received exact prefix credit. Report all 2,100 cases alongside the representable subset. Availability of a spelling cannot establish why it lost. [Workbench](workbench-wave2.md) breaks down coverage and failure reasons.

## Foundation validation

The same learner is used for fitting, reopening, prediction and scoring. These are experimental results from the 10k graph revision `f0775c1b95a3410eb5c6ee0a28f9839dcdcddb190335637e3fb8cee26f1599f7`. Rust and cold CLI scoring agreed on all aggregate measures below.

Panel | Targets | Pooled unknown | Bits per target | Perplexity | Top 1 | Top 5
---|---:|---:|---:|---:|---:|---:
Original | 16,261 | 2,825 | 3.728850 | 13.25854 | 29.94% | 54.68%
Confirmation | 14,026 | 2,261 | 3.680141 | 12.81837 | 31.01% | 56.11%

The first 60 training stories supply 1,592 exact forms plus one unknown bucket. ASCII whitespace separates tokens. Case and attached punctuation matter. Each line's first token is context only. There is no end symbol. All remaining targets contribute log loss. Unknown earns no lexical accuracy credit. Ties at the rank cutoff receive fractional credit. Perplexity is two raised to mean negative log probability in bits.

Evaluation gives each distinct unfamiliar input form one temporary identity for the duration of its story, shared across lines. Known forms reuse their training identities. Each new story starts with the same trained vocabulary and identity capacity. Exhausting the available IDs in one story still fails explicitly. This does not change the output vocabulary or unknown-word scoring.

Story scores are summed in canonical order for each metric. Reordering independent stories preserves aggregates while position arrays, progress and population hashes reflect input order. After changing first-address qualification from a uniform baseline to a frequency baseline, all 30,287 position records, fitted policies and both aggregate scores matched [the original qualification](https://github.com/chrishayuk/qlm/blob/6ddd60a33b4038aa8b901487f18a86f0d21df9f1/docs/archive/qualification.json). The progressive 10,000-story fit changed from `0799815c` (0.2.2) to `f0775c1b` (0.2.3) because the pin covers the qualification evidence. Intervention pins and report digests also changed. The [frequency qualification record](https://github.com/chrishayuk/qlm/blob/bf65934ff371d037edc57f50e1736706177fb7d7/docs/archive/qualification.json) preserves those pins. The [graph plan qualification](archive/qualification.json) records the same fit with pin `8d32d24f`. The graph schema changes model identity. The evaluation positions and scientific scores are identical.

## First-address controls

The Rust regression uses eight seeds per population with its own generator. The public CLI check defaults to eight Python seeds. The expanded check used those same eight plus 56 more, for **64 seeds per population**. The [192 recorded rows](../scripts/qualify/frequency/expected-64.txt) combine the two runs on `7057b58f` in population and seed order. Reproduce them from the repository root with Python 3.12 and the release CLI.

```bash
cargo build --release --locked -p qlm-cli
out=$(mktemp -d)
python3 scripts/qualify/frequency/iid.py target/release/qlm "$out/controls" --seeds 64 > "$out/actual.txt"
diff -u scripts/qualify/frequency/expected-64.txt "$out/actual.txt"
```

Columns give the population, zero-based seed index (add 11800 for the Python seed), first operation (`None` for a refused fit) and active extension count. Each fit uses 100 stories of 64 tokens from 16 forms. The first address uses the opening 80 stories. The learner admitted **0/64** flat and **0/64** Zipf independent draws, and **64/64** structured controls (`runs`). Every structured control selected operation 1. Only 52 qualified an extension.

The same seed drives all three populations. Each structured control sorts its corresponding Zipf sample within each story, preserving counts. These paired controls test sensitivity to order. They do not establish a general false acceptance rate.

## Reproduction

Use [the specified partition](training.md). File digests are SHA-256 over NUL-separated bytes.

File | Digest
---|---
train10000 | `3c0a209caa843e59e6ca51eab52bafe1966eb84668e0ffb71e5a033a66a655c8`
held | `0cb99f376cd5da73841985085bf5295591ca94b7339840591a0c64094645016b`
confirm | `edb74cdbf8e06ebb4ea8e5df8f1e557feeb575a5e420cc2f30d53f9affea1d30`

Set `QLM_DATA` to that directory. Build the crate-local qualification driver and public CLI. The replay rejects mismatched input hashes, starts three separate processes and checks the recorded fits, scores, intervention pins and public evaluation. Scientific outputs remain in a new local directory.

```bash
cargo build --release --locked -p qlm-foundation --example qualify
cargo build --release --locked -p qlm-cli
python3 scripts/qualify/panels.py "$QLM_DATA" "$(mktemp -d)/qualification"
```

The driver reopens between initial training, continued fitting and evaluation. It checks both rounded perplexities, withdrawal sensitivity and exact restoration of the prompt distribution, ordered support and seeded generation. [Recorded outputs](archive/qualification.json) include selected programs and pins. The small README fixture tests mechanics. Its scores have no scientific standing.

Keep [historical protocols](archive/README.md) separate. A different alphabet, prefix policy, normalization denominator or training exposure can reverse the ordering.

## Graph format comparison

Run the panel procedure in separate clean checkouts of the [Learn baseline](https://github.com/chrishayuk/qlm/tree/19de1fbc58b7ab841edace173c13feaa9ed10eb2) and this change. Keep the resulting qualification directories and their respective CLI binaries separate. Supply their paths as environment variables and use the same verified population for both runs.

```bash
python3 scripts/qualify/authority.py "$BASE_CLI" "$BASE_RESULTS" "$NEW_CLI" "$NEW_RESULTS" "$QLM_DATA/held"
```

The comparison checks the entire two panel results except their pins and report digests. It also checks four prompts on the qualified, withdrawn and restored revisions, comparing every prediction field except the model pin. Case 133 includes all 1,458 ordered witnesses. The seeded prompts cover generation, empty input and multiple lines. A separate synthetic regression exercises independent permissions, direct allocation, a temporary loss of the third definition and restoration after relearning.
