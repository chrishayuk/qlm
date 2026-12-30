# QLM Universal Graph Research · second window

27 December 2026 · [Full report](REPORT.html) · [Readable source](REPORT.md) · [Protocol](DESIGN.md) · [Research ledger](report/LEDGER.md)

This directory is a stand-alone Rust research spike. It is not loadable as a production model. Open REPORT.html locally with the rest of the folder present to follow data links. The report itself needs no server or network. The local archive contains the original book files with their distribution notices. No production checkpoint is required.

## Verify the record

Start in this directory. The original system used macOS, Rust and Cargo 1.98.0 and Python 3.12.2. Use Python 3.11 or later with assertions enabled. Verification reads the saved files. It does not execute any saved Mach-O binary. The plans are local Python source. All newly executed model code can be rebuilt offline.

```sh
shasum -a 256 -c SHA256SUMS > /dev/null
python3 check_plans.py
python3 verify_bundle.py
python3 verify_twins.py
python3 verify_joint.py
python3 check_report.py
```

The first check is for the distributed record. Run it before building or generating anything there. The second writes specifications to a private scratch directory and compares their byte hashes against the freeze records. Frozen score-only assessments may include a serialized older model as their input. For instance, the historical audit uses the frozen sharing fits and the paired speed benchmark uses the frozen operand fits. The third validates original source and binary digests, inputs, outputs, stage receipts and replays, printing a resource table. The other two read back the matched source interventions and the candidate identities.

Deterministic equality ignores numeric microseconds only. This includes keys named us, names ending with _us and two nested timing vectors in invent::Set. The verifier preserves vector lengths, node counts, edge counts, candidate identifiers, programs, counters and scores. Freeze hashes of raw files include clocks. See report/LEDGER.md for the original clock-comparison issue and earlier attempted runs. The SHA file covers the bundle contents except itself. Build caches are omitted.

## Run from source

Knotrail is included in vendor. Locked registry inputs are in dependencies. The directory .cargo contains the offline source configuration. Start each command at the root of this bundle. One build job and serial model runs limit interference. Increase the explicit alarm if a slower machine requires it. All Rust subcommands below read JSON lines from standard input and write JSON lines to standard output. Do not redirect results into runs.

```sh
perl -e 'alarm 600; exec @ARGV' cargo fmt --check
perl -e 'alarm 600; exec @ARGV' cargo clippy --offline --locked -j 1 --all-targets -- -D warnings
perl -e 'alarm 600; exec @ARGV' cargo test --offline --locked -j 1
perl -e 'alarm 900; exec @ARGV' cargo build --release --locked --offline -j 1
perl -e 'alarm 300; exec @ARGV' python3 reproduce.py witness/case:3 joint/joint grow/edits:3 twins/silent
```

The last command fits on the chosen specification row and tests the newly produced model where applicable. It checks the result of each stage against the frozen output. Row indices start at one. Without a suffix only the first row runs. Increase the bound for full series. These commands do not alter the record.

```sh
perl -e 'alarm 2400; exec @ARGV' python3 reproduce.py --all twins/silent twins/twins
perl -e 'alarm 2400; exec @ARGV' python3 reproduce.py --all joint/joint grow/edits
perl -e 'alarm 2400; exec @ARGV' sh cold_sample.sh target/release/ug
```

The cold sample covers each earlier study including both corpus-wide comparisons. JOINT was added afterwards. To build in a new folder with empty Cargo home and target caches use the following. Its last line gives the binary to pass to reproduce.py with --exe. It leaves a separate temporary build for inspection.

```sh
perl -e 'alarm 1200; exec @ARGV' sh cold_build.sh
```

## Rust-only example

These commands rerun both halves of the ambiguous-training experiment directly in a new directory. The model output is piped back into the graph executable with no Python processing. The new file includes acquisition clocks, so use reproduce.py for deterministic comparison.

```sh
out=$(mktemp -d)
perl -e 'alarm 1800; exec @ARGV' target/release/ug ttrain < runs/twins/silent.spec > "$out/silent.model"
perl -e 'alarm 600; exec @ARGV' target/release/ug ttest < "$out/silent.model" > "$out/silent.eval"
```

## Map of studies

Read the exact frozen specifications under runs. Each path below is a reproduce.py argument. Add --all for every line. The complete parameters and seeds are the corresponding .spec file. Parent programs from development are either supplied by value in the spec or referenced by a relative filename. Do not move or rename runs/pilot5 or corpus.

| Study and input | Acquire | Evaluate | Meaning |
|---|---|---|---|
| revision/d0, revision/d1 | rtrain | rtest | Unique and repeated feedback, archive and guarded growth |
| invent/links | itrain | itest | Motion grammar, ablation, consolidation, transfer |
| audit2/d0, audit2/d1 | audit | single stage | Changed horizon with frozen fits |
| alias/links | alias | single stage | New counterexamples to shortcut programs |
| witness/case | example | single stage | Prefix traces of the first three layouts |
| novel/filters | ntrain | ntest | Unlabelled source controls |
| twins/silent, twins/twins | ttrain | ttest | Ambiguous and informative target training |
| ports/wires | ptrain | ptest | Operand separation |
| power/frozen | pairbench | single stage | Paired graph compiler check |
| square/properties | square | single stage | Unstructured horizon and predicate checks |
| share/forks | strain | stest | Read certificates and empirical priorities |
| history/forks | history | single stage | Versioned read audit |
| drift/stream | dtrain | dtest | Changing and corrupted feedback |
| words/words-2000-65536 | wtrain | wtest | Natural next words |
| words/words-2000-32768, words/words-34768-32768 | wtrain | wtest | Half-slice text refits |
| bridge/span | btrain | btest | Corpus to symbol transfer |
| choice/pool | ctrain | ctest | Active disclosure in a corpus |
| grow/edits | gtrain | gtest | Loop edits, candidate credit and search |
| joint/joint | jtrain | jtest | Joint completion and exhaustive enumeration |

The Rust files in src are the final unified research executable. Each study has its own source snapshot, frozen executable, manifest, original planner and runner. The command selector determines the experiment protocol. It is never used to route an input to a semantic solver. Keep fallback controls separate from acquired program results. The current runner study.py is provided for *new* experiments. It requires a new empty path that does not yet exist, a release build and an explicit plan, split and documentation list. Do not use the historical names.

## Report sources

The section sources live in report, with the raw CSV tables under tables. The protocols at the root declare the populations, treatments and costs. The distributable HTML and Markdown are already generated. For a new derived copy, in a disposable duplicate, the reporting scripts use the Python Markdown package 3.6, including its tables and toc extensions.

```sh
python3 verify_bundle.py > tables/verified.csv
python3 report/metrics.py
python3 report/build.py
```

The corpus, full resource receipts, seed planners, SHA manifests and recorded failures are included for audit. Rerunning an experiment does not require Python Markdown or a network connection.

For a direct audit of the reported measurements use `python3 check_report.py`. It checks internal references, table shape, the measured single-position changes in the three worked cases and key numbers in the CSVs. The optional Git provenance check is `python3 report/check_pin.py /path/to/qlm /path/to/knotrail` if both local repositories retain the two pinned objects. It reads the committed objects and compares the included Knotrail files byte for byte. To repackage a completed directory use `python3 pack.py /path/to/new-folder`. It refuses to replace an existing destination or archive.
