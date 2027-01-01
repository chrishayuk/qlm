# Full inventory with bulk publication

**Record of `lexical-native-v2` at `62d7ba49`.** The current definition is v3. It opens a revision without refitting, so `edit_verified` and full parent verification on `set_spans_with` no longer exist, and the rejection script below expects the v2 message. See the [crate README](../../../crates/qlm-lexical/README.md) and its [v3 costs](../../../crates/qlm-lexical/BENCHMARKS.md).

This follow-up keeps every recorded span, including keys that fail the local
screen. It uses released Knotrail 0.10.2. Core owns all storage and indexes.
The prediction rule, proposal paths and screen remain unchanged.

## Breaking lexical format change

The predictor node declares `lexical-native-v2/log2-libm-0.2.16`. The first
import hashes the same identifier. The v1 writer at `6397b616` stored
suffix traversal order. The original bulk prototype at `7de8513a` reused
that identifier for fourth-occurrence order. Keep those repositories
with the exact code that wrote them. Neither is a v2 input. Use a new fit
for v2 and re-establish any interventions explicitly. A refit alone cannot
preserve historical pins, manual withdrawals or downstream references.

The [rejection test](reject-incompatible.sh) uses the release example
`lexical_exchange` from two isolated builds. Build each with
`cargo build --release --locked -p qlm-api --features foundation2 --example lexical_exchange`.
Run the following once per archived reader, with a fresh output path.

```sh
bash scripts/qualify/native-lexical/reject-incompatible.sh "$V1_READER" "$V2_READER" "$OUT"
```

It checks equal predictive receipts and distinct pins, rejection in both
directions and successful reopening by the original reader after a rejected
attempt. The Rust unit test also changes only the declared version in an
otherwise valid revision and checks head, pinned read, append and withdrawal
fail before changing state. No legacy loader is included.

On macOS arm64 both archived readers rejected the v2 exchange repository
and the v2 reader rejected both of their repositories. Repeating the v2
read against the six archived producer artifacts from runs 53041876350
and 53041963914 (macOS, Ubuntu and Windows) rejected all six. The v2
exchange pin starts with `ac2a37d0`. The [prediction digest](exchange.txt)
was identical for all three builds. The four synthetic prediction profiles
passed the existing quality checks after refreshing only their revision pins.

The large natural-corpus timings, graph sizes and pins below describe
the earlier bulk prototype. The current synthetic fixtures exercise the v2
identifier. The natural 100k graph has not been rebuilt under v2.

## Initial source and subsequent edits

The [initial writer](../../../crates/qlm-lexical/src/graph/bulk.rs) uses
`ordered2::load`. It sorts references by native ID, then supplies the two
declarations for each key as Core consumes them. The ordered inventory,
fit trie and Core staged objects still occupy memory. QLM no longer
constructs the initial edit list.

Core records an import source digest. Hash the exact predictor version and
each original story separately with `knotrail::pin`, concatenate the
fixed-length digests in that order and pin that sequence. Empty stories,
NUL and order matter. Every story, typed definition and proof remains in
the repository. For an independent source check, open the first pin, read
its ordered stories, rebuild into an empty repository and compare the
entire root pin. Core's `verify_history` audits the imported graph and
replays later commits. It cannot independently regenerate an import from
edits. The source test checks a NUL boundary collision, reimports the
stories, and compares Core state against a separate native edit commit.

Inventory slots follow the fourth fit occurrence, shorter suffix first on
ties. The fit prefix only grows on append. The slot and edge identity of
every existing member therefore survives. Cold projection reconstructs
the original trie order from graph keys for deterministic indexing. The
ordered membership change affects graph state relative to the prior
prototype. A fresh fit and an append with the same observations and
standing must give identical graph state. Revision pins include history.

`set_spans_with` retains full parent verification. `edit_verified` accepts
an already opened immutable model, checks the current head against that
pin, hashes touched objects on read and replaces the requested standing
edges. It cannot detect damage in untouched objects since the previous
audit. Every cold open still verifies the entire revision. The verified
parent remains immutable. A second edit must establish the new pin.

## Real training prefixes

Three [1,000-story trials](bulk.natural.json) reproduce every original
prediction receipt including the 72,082 distributions, 294,837 keys,
scores, proposals and generations. The [prior native runs](native.natural.json)
and bulk runs were separate. Times are medians, RSS is the largest peak.

| 1,000 stories | First native | Bulk |
|---|---:|---:|
| Repository bytes | 391,819,600 | 228,632,496 |
| Peak fit RSS, MB | 2,327.33 | 590.04 |
| Fit, ms | 3,217 | 1,609 |
| Verified open, ms | 3,408 | 3,884 |
| Predict batch, ms | 262 | 297 |

The [10,000-story run](bulk-10k.jsonl) retained 2,546,585 keys with
131,939 passing the screen. The fit took 16.76 s, peak process RSS was
4.92 GB, and the repository used 1,963,832,520 bytes. Cold verified open
took 49.62 s. With the model already open, withdrawing `un` took 19.956 ms
and added 20,480 bytes. A third process reopened the child and verified
the withdrawal. This is one trial under shared load. The 2 GB fit memory
and 230 MB disk objectives remain open. No selective materialisation or
Core encoding estimate enters these totals.

## Reproduce

The private training stream and exposed 1k comparison panel remain external.
The large runs use only the SHA-checked prefix and public synthetic prompts.
Run from the repository root on macOS. Supply unused directories.

```sh
d=scripts/qualify/native-lexical
python3 -B "$d/compare.py" "$d/native.natural.json" "$d/bulk.natural.json"
python3 -B "$d/check-scale.py"
cargo build --locked --release -p qlm-api --features foundation2
rustc --edition 2021 -O -Dwarnings "$d/driver.rs" --extern qlm_api=target/release/libqlm_api.rlib -L dependency=target/release/deps -o target/bulk
python3 -B "$d/natural.py" "$TRAIN" "$PANEL" target/bulk
cargo build --release --locked -p qlm-lexical --example native_scale
python3 -B "$d/scale.py" target/release/examples/native_scale "$TRAIN" target/scale10 10000
```

## Growing inventory

The original one-story append left inventory size unchanged. To exercise
insertion, [the paired driver](growth.rs) appends ten stories from the
same training stream instead. It fits the first 1,000, publishes stories
1,001 through 1,010 in one commit, then cold-opens and checks story order.
The inventory grows from 294,837 to 297,049. Compare each library using
the same executable source and a new output directory.

```sh
d=scripts/qualify/native-lexical
b="$CHECKOUT/target/release"
rustc --edition 2021 -O -Dwarnings "$d/growth.rs" --extern qlm_api="$b/libqlm_api.rlib" -L dependency="$b/deps" -o target/growth
target/growth "$TRAIN" "$NEW_DIR"
```

[One run per writer](growth.json) under shared load gave 138,826,624 bytes
of growth in 34.00 seconds on `9b8d7081` and 109,072,352 bytes in 22.19
seconds on `91320a03`. The receipt covers every byte prefix of the added
stories, full scores and proposals with revision pins removed. It matched
exactly. Both writers publish changed evidence only. This comparison also
changes the initial publication and membership order. It cannot isolate the
cost of a single inventory slot. Scattered writes remain expensive.

## 100,000 natural stories

The [original packed learner](packed-100k.jsonl) and
[bulk writer](bulk-100k.jsonl) used the entire frozen training stream.
Each produced 20,178,300 recorded spans and 919,932 screen passes.
The public ten-line lesson exercises 457 prefixes including empty and
end-of-line positions. The SHA-256 of all 117,449 little-endian f64
probabilities agreed exactly. This comparison checks sampled prediction
parity. It does not test the whole vocabulary, causal utility of the
screen, or every possible continuation.

| Single run on a shared 128 GiB Mac | Packed 5d0161a4 | Native 91320a03 |
|---|---:|---:|
| Initial repository bytes | 1,399,386,408 | 15,407,928,192 |
| Fit seconds | 33.341 | 217.697 |
| Peak fit RSS, decimal GB | 5.503 | 38.309 |
| Cold verified open seconds | 37.218 | 1,073.561 |
| Open and edit process peak RSS, decimal GB | 6.314 | 24.424 |
| Bytes added by one withdrawal | 7,520,256 | 12,288 |

Cold means a new process. The OS file cache was not cleared. Wall times
include contention from unrelated work. The native graph occupied 11.0
times the disk and 6.96 times the peak fit memory. The 32 GB fit target
remains open. An edit on the already verified open native model took
85.833 ms. The historical static edit path reopens the model internally,
so its latency is not a matched comparison. Each run records a separate
child verification phase. No command relaxes the verification requirement.

The natural fit retains every candidate. The selective checkpoint study
runs separately. For the Core workload, keep the actual use IDs, labels,
typed properties, provenance, order and full inventory. Measure first
reverse lookup, edge lookup and historical traversal as well as initial
opening if the physical indexes change.

```sh
d=scripts/qualify/native-lexical
cargo build --release --locked -p qlm-lexical --example native_scale
python3 -B "$d/scale.py" target/release/examples/native_scale "$TRAIN" target/scale100 100000
bash "$d/packed-scale.sh" target/frozen "$TRAIN"
```

The [reference harness](packed-scale.sh) stages the original source in an
unused directory. It adapts the two single-key edit calls in the measurement
driver to the historical public API. The archived engine source stays intact.
