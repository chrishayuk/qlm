# Foundation validation

The same learner is used for fitting, reopening, prediction and scoring. These are experimental results from the 10k graph revision `0799815cea084827bf48316aa35fcec7389da208495c86f5f60a8a86a60c40a9`. Rust and cold CLI scoring agreed on all aggregate measures below.

Panel | Targets | Pooled unknown | Bits per target | Perplexity | Top 1 | Top 5
---|---:|---:|---:|---:|---:|---:
Original | 16,261 | 2,825 | 3.728850 | 13.25854 | 29.94% | 54.68%
Confirmation | 14,026 | 2,261 | 3.680141 | 12.81837 | 31.01% | 56.11%

The first 60 training stories supply 1,592 exact forms plus one unknown bucket. ASCII whitespace separates tokens. Case and attached punctuation matter. Each line's first token is context only. There is no end symbol. All remaining targets contribute log loss. Unknown earns no lexical accuracy credit. Ties at the rank cutoff receive fractional credit. Perplexity is two raised to mean negative log probability in bits.

Evaluation gives each distinct unfamiliar input form one temporary identity for the duration of its story, shared across lines. Known forms reuse their training identities. Each new story starts with the same trained vocabulary and identity capacity. Exhausting the available IDs in one story still fails explicitly. This does not change the output vocabulary or unknown-word scoring.

Story scores are summed in canonical order for each metric. Reordering independent stories preserves aggregates while position arrays, progress and population hashes reflect input order. Against `0a832f26`, all 30,287 position records, model pins and intervention pins reproduced exactly. The changed summation order moved aggregate perplexities by less than 4 × 10⁻¹³. The [qualification record](archive/qualification.json) uses the canonical sums.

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
