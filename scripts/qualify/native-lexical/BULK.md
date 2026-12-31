# Full inventory with bulk publication

This follow-up keeps every recorded span, including keys that fail the local
screen. It uses released Knotrail 0.10.2. Core owns all storage and indexes.
The prediction rule, proposal paths and screen remain unchanged.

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
cargo build --locked --release -p qlm-api --features foundation2
rustc --edition 2021 -O -Dwarnings "$d/driver.rs" --extern qlm_api=target/release/libqlm_api.rlib -L dependency=target/release/deps -o target/bulk
python3 -B "$d/natural.py" "$TRAIN" "$PANEL" target/bulk
cargo build --release --locked -p qlm-lexical --example native_scale
python3 -B "$d/scale.py" target/release/examples/native_scale "$TRAIN" target/scale10 10000
```
