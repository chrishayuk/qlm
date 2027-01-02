# Qualifying qlm-lexical independently

The ladder table below was recorded for `lexical-native-v4`. [The v5 ladder](evidence/v5/ladder.json) has the same predictions, counts and offers, and different pins and storage. [The v9 ladder](evidence/v9/ladder.json), the one replay now compares, blends the halves log-linearly: its full arm scores 1.8377, 2.0014 and 2.2271 bits per byte at 100, 1,000 and 10,000 stories, worse than v8 at the two larger sizes, with the same coverage and hits. Its held stories include endings training never had, where a product of two confident halves is not rescued as a linear blend is. See [the measurements](../../scripts/qualify/native-lexical/blend.md#robustness-on-shifted-text). Fitting takes 0.13, 0.35 and 1.91 s. [The v8 ladder](evidence/v8/ladder.json) measures the blend on the check stories: its full arm scores 1.8435, 1.8988 and 2.0871 bits per byte at 100, 1,000 and 10,000 stories against 1.7904, 1.9353 and 2.0999 under v7, with the same coverage and hits. At 100 stories 20 check stories measure the blend, and it is worse than v7's fixed weight. Fitting takes 1.1, 1.7 and 2.2 s against 0.08, 0.13 and 0.27 s, since a second model is counted and the check stories are scored. [The v7 ladder](evidence/v7/ladder.json) blends the spans by Kneser-Ney and reads the story so far: its full arm scores 1.7904, 1.9353 and 2.0999 bits per byte at 100, 1,000 and 10,000 stories against 1.7994, 1.9720 and 2.2329 under v6, with the same coverage and hits. It was not recorded at 100,000. [The v6 ladder](evidence/v6/ladder.json) stores the word contexts. Its full arm scores 1.7994 bits per byte at 100 stories against 1.8012 under v5 and is unchanged at 1,000, 10,000 and 100,000, with the same coverage and hits. The word contexts raise storage from 2.4 to 2.8 MB at 100 stories and from 24.0 to 24.7 MB at 100,000. v4's predictions and counts equal v3; the other v3 records stand. The tables marked earlier describe the packed implementation and are kept as its record. See the [native experiment](../../scripts/qualify/native-lexical/README.md) for the v2 storage costs.

Run from the workspace root. Cargo needs the locked public Rust dependencies. The default suite uses only the [public fixtures](fixtures/README.md) and deterministic generators.

```bash
cargo test -p qlm-lexical
cargo bench -p qlm-lexical
cargo test --release --locked -p qlm-lexical
cargo run --release --locked -p qlm-lexical --example tokenisation
cargo run --release --locked -p qlm-lexical --example vocabulary
cargo run --release --locked -p qlm-lexical --example withdrawal
```

The tests compare every entry in 91 byte-and-stop distributions and 36 offers with source masks. They exercise malformed states, cancellation, stale writers, exact prior revisions, standing changes, predictions caused by edited evidence and rule parameters, replay verdicts, a naive restatement of the screen, simultaneous edits, random UTF-8 and histories of model changes. The 100-story fast profile checks exact model and data identities, per-story score bits and coverage. A change in semantics needs a separately named reference and a report of the differences. Keep the old evidence.

## Test the dependency boundary

Use a fresh destination. The [isolation script](scripts/isolate.sh) copies only this crate and the workspace metadata and lockfile. It resolves offline, checks all dependency edges including development and optional dependencies, runs the tests and examples and builds the benchmarks. It rejects other QLM crates, Python bindings and Workbench dependencies.

```bash
cargo fetch --locked
bash crates/qlm-lexical/scripts/isolate.sh "$PWD/target/alone"
cd target/alone
cargo bench --offline --locked -p qlm-lexical
```

Return to the original root or keep using the isolated workspace for the remaining commands. The independent lexical workflow runs the 100 and 1,000 story profiles on relevant pull requests. The weekly job adds Criterion, statistical replication and 10,000 stories. Manual dispatch with `full` adds 100,000. Foundation owns end-to-end qualification and the separate platform exchange workflow. There is no million-story profile within the current model limits.

## Reproduce the ladder

```bash
bash crates/qlm-lexical/scripts/scale.sh results 100 1000 10000 100000
```

Supply a new directory. [The harness](scripts/scale.sh) records OS, CPU, RAM, compiler, revision where available, input SHA-256, held story digest, graph pin and measurements in `results/report.json`. Fit, exact reopen and evaluation use separate processes. Peak resident memory includes the process, inputs and preparatory work. Fresh reopen reconstructs from the pinned graph with no retained model in memory. OS caches can be warm. Storage sums file lengths in the dedicated model directory, including companion files. Timing and storage observations vary across machines.

[The generator](examples/scale/panel.rs) starts from seed `0x45464131`. Training prefixes are nested, use a small repeated vocabulary and end in numbers. The same 64 shifted stories at each size include six endings absent from training. The last ASCII-space boundary defines the prompt for a single prediction. Coverage tests exact spelling anywhere in the shortlist. Top one uses the highest original lexical probability with ascending spelling for ties. Neither decision uses the ending as input. Total story bits include all bytes, separators and one stop. Divide their sum by the sum of original UTF-8 byte lengths.

Synthetic replay fails on any change to corpus or model pins, inventory, identity counts, per-story bits, baseline bits per byte, charged counts, offer totals or individual coverage and hit indicators. The [v4 ladder receipt](evidence/v4/ladder.json) was recorded on Apple M3 Max, 16 cores, 128 GiB, Darwin arm64, Rust 1.98.0, from the v4 working tree on `d91c5604`. A fit now also measures the five word sources. Every field the replay compares, other than the pin, equals the [v3 receipt](evidence/v3/ladder.json). Times are single observations on a quiet machine.

| Stories | Fit ms | Reopen ms | Fit / open / evaluation peak bytes | Stored bytes | Candidates / kept | Proposal p50 / p95 µs |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 108.52 | 38.07 | 21872640 / 12320768 / 12681216 | 3416064 | 4256 / 210 | 250 / 279 |
| 1,000 | 194.18 | 77.94 | 34193408 / 17498112 / 18382848 | 6922240 | 8475 / 397 | 253 / 279 |
| 10,000 | 461.80 | 162.57 | 63799296 / 24690688 / 26853376 | 12103680 | 13152 / 405 | 260 / 339 |
| 100,000 | 3388.94 | 728.46 | 170672128 / 63553536 / 90488832 | 27092112 | 13152 / 409 | 264 / 931 |

| Stories | Uniform | Marginal | Byte four-gram | Spans disabled | All spans | Shuffled flags | Full |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 7.61555 | 4.65281 | 2.31253 | 2.23924 | 1.96633 | 2.00662 | 1.80117 |
| 1,000 | 7.61555 | 4.66899 | 2.90927 | 2.23490 | 2.34753 | 2.28075 | 1.97199 |
| 10,000 | 7.61555 | 4.69818 | 3.48477 | 2.26283 | 2.52595 | 2.44971 | 2.23294 |
| 100,000 | 7.61555 | 4.72577 | 3.99097 | 2.29011 | 2.68128 | 2.62953 | 2.47747 |

The v3 comparator keeps 210, 397, 405 and 409 keys where v2 kept 209, 397, 404 and 407. Full bits per byte move in the sixth decimal place. Each size still has 58 of 64 covered and correct and 0 of 6 novel endings, and the full arm still loses to spans disabled at 100,000. On this panel the change of comparator has no practical effect.

Opening no longer refits. The same harness on unchanged `62d7ba49` and on v3, one run after the other:

| Stories | Reopen ms, v2 | Reopen ms, v3 | Open peak MB, v2 | Open peak MB, v3 | Fit ms, v2 | Fit ms, v3 |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 69 | 46 | 14.0 | 12.4 | 113 | 127 |
| 1,000 | 178 | 98 | 20.4 | 17.5 | 195 | 189 |
| 10,000 | 832 | 355 | 37.5 | 26.5 | 756 | 656 |
| 100,000 | 6185 | 1398 | 137.2 | 65.7 | 5025 | 5290 |

A v3 open loads the repository history, reads every declaration and sorts the word starts. `Model::verify` adds the refit an open used to include. Append loads once and refits once, where v2 loaded twice and refitted the parent and the extension. A standing change reads only the touched declarations.

### Earlier packed implementation

The [earlier receipt](evidence/canonical/ladder.json) was recorded at `72bc5270`.

| Stories | Fit ms | Reopen ms | Fit / open / evaluation peak bytes | Stored bytes | Candidates / kept | Proposal p50 / p95 µs |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 56.74 | 2.89 | 6144000 / 5914624 / 6488064 | 311296 | 4256 / 209 | 150 / 170 |
| 1,000 | 53.03 | 11.22 | 8421376 / 7716864 / 8503296 | 688128 | 8475 / 397 | 154 / 171 |
| 10,000 | 127.04 | 88.11 | 23642112 / 17448960 / 19988480 | 2170880 | 13152 / 404 | 153 / 196 |
| 100,000 | 862.56 | 919.09 | 135528448 / 98369536 / 122617856 | 14270464 | 13152 / 407 | 158 / 217 |

| Stories | Uniform | Marginal | Byte four-gram | Spans disabled | All spans | Shuffled flags | Full |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 7.61555 | 4.65281 | 2.31253 | 2.23924 | 1.96633 | 2.00662 | 1.80117 |
| 1,000 | 7.61555 | 4.66899 | 2.90927 | 2.23490 | 2.34753 | 2.28075 | 1.97199 |
| 10,000 | 7.61555 | 4.69818 | 3.48477 | 2.26283 | 2.52595 | 2.44971 | 2.23290 |
| 100,000 | 7.61555 | 4.72577 | 3.99097 | 2.29011 | 2.68128 | 2.63016 | 2.47747 |

These two tables are the earlier record. Lower bits per byte is better. Each arm respects legal UTF-8 and stopping. The disabled arm retains the historical and local half and returns the other half to byte frequencies. All spans uses every recorded candidate. Shuffling permutes flags within length and binary discovery-count buckets at seed 1987. The receipt also includes words and prompt alone, a count penalty and bytes per identity. Each size had 58/64 covered and correct, including 0/6 novel endings. Full scoring worsened with scale and lost to disabled at 100,000. These tiny templates saturate at 13,152 candidates. They exercise regression and scaling machinery and cannot predict real-corpus memory or accuracy.

## Supply an independent panel

Set `PANEL_DIR` to a directory with one `N.json` and one `N.sha256` per requested profile. Use UTF-8 JSON with exactly two string arrays, `train` and `held`. Put only the lowercase hexadecimal SHA-256 of the exact JSON bytes in the checksum file. Record the original source, split, licence and common ancestry before evaluation. Keep private inputs and any derived models outside version control.

```bash
PANEL_DIR=/path/to/pinned-panels bash crates/qlm-lexical/scripts/scale.sh external-results 1000
```

The file limit is 200,000,000 bytes. Supply exactly N training stories within the [model bounds](README.md) and 1–1,000 distinct held stories of at most 8,192 bytes, absent from training. End each held story in a single final form following one ASCII space and a nonempty prompt without trailing whitespace. Invalid pins, sizes, boundaries and exact overlap fail closed. The harness cannot establish independence of related stories. External panels use their own pins and bypass the synthetic expectation table. Keep fixed-word Foundation, v11, v12 and five-gram comparisons in external research. Match observations and evaluation positions, report representation losses and distinguish standalone, hybrid and learned rankings.

## Costs and scientific controls

[Criterion](benches/qualification/main.rs) takes 12 samples with 250 ms warmup and a one-second target per benchmark. Some operations run longer. The [v3 local run](evidence/v3/criterion.txt) includes those warnings, as does the [earlier one](evidence/canonical/criterion.txt). Run on unchanged `62d7ba49` immediately before, the medians were 271 ms for withdrawal, 312 ms for restoration, 366 ms for append and 164 ms for cold reconstruction. Under v3 they were 29 ms, 30 ms, 211 ms and 135 ms. The prediction and fit intervals of the two runs overlap. Timings cover ingestion through graph publication, reconstruction, identity materialisation, single-key audit, next event, proposals, spelling at four lengths, append, withdrawal and restoration. Discovery and qualification are fused during build. The ladder divides candidate count by total build time. An audit scans witnesses independently. Neither measure isolates an internal phase. Use repeated measurements on a quiet matching machine before making performance claims.

```bash
cargo run --release --locked -p qlm-lexical --example capabilities
cargo run --release --locked -p qlm-lexical --example selective
cargo run --release --locked -p qlm-lexical --example statistics -- target/new-study
```

* [Expression and retention](evidence/v3/capabilities.json) — all eight unfamiliar forms had finite cost and preserved identity through append. Five were offered after prompt exposure. Greedy generation reproduced zero. The no-exposure control used one shared prompt. These are probes of distinct capabilities. The first ten teaching stories all became more expensive after append, costing 98.338 extra bits in total (99.855 in the [earlier record](evidence/canonical/capabilities.json)). This measures retention on training text. Holding the final 16 bytes constant, a third-word change gave 0.463 total variation in the next-event distribution and a fourth-word change gave zero in the supplied minimal pairs.
* [Selective audit](evidence/v3/selective.json) — replacing only the last check story kept discovery fixed. Under v3 a key is compared with the shorter suffixes that passed, so a key must also be audited again when one of those decisions flips. The union of the old and new windows named 530 of 4,282 keys and flipped decisions added 120 extensions, skipping 3,632. All results agreed exactly with exhaustive audit, with 24 losses and zero gains. The timings exclude both complete fits and were taken on a busy machine. The [earlier record](evidence/canonical/selective.json) needed only the 530 window keys. Changes to discovery or the consuming predictor require separate validation.
* [Statistical protocol](STATISTICS.md) — use a fresh output path. Reproduce calibration and independent confirmation across whole producer worlds. The current filter admits false structure on every null family, under v2 and under v3. The alternative screens lose genuine rare signals. No change to the operating rule is authorised by these diagnostics.
