# QLM 0.6 • trust and TinyStories

Research-only. See DESIGN.md, PLAN.md, CHECKPOINT.md and REVIEW.md. No engine patch, release, production model, generation or training recommendation is embedded. All graph operations, fits, masks, probabilities, training orders, outcome scores and oracle decisions are in Rust.

## Reproduce the main experiment

Use a fresh directory, Rust 1.98.0, Python 3.12, Bash and cached locked Cargo dependencies (including Knotrail da17de7f90a6431fc90a43d95a83e1405257ef31). The archive contains a read-only copy of each experimental population. The main run used arm64 macOS. Math library differences can affect exact receipt equality.

```sh
a=/absolute/path/to/qlm-native-trust-20261227
r=$(mktemp -d)
export CARGO_TARGET_DIR="$r/cargo" O="$r/out"
mkdir -p "$r/src" "$O/graph" "$O/runs" "$O/verify"
tar -xf "$a/research-source.tar.gz" -C "$r/src"
cp -R "$a/header" "$a/data" "$a/v05" "$O/"
cd "$r/src"
perl -e 'alarm 3600;exec @ARGV' bash bench/trust/replay.sh
for file in "$a"/runs/*.jsonl;do cmp "$file" "$O/runs/$(basename "$file")";done
```

The anonymous QLM checkpoint for the working session comes from v0.5. Raw processed word records, story ordinals, overlap flags, table weights and every test event are included. Reconstruct data with Python and pyarrow if the original Parquet snapshot is installed. No remote download required for the bundled version.

```sh
mkdir "$r/data"
python3 bench/trust/raw.py /path/to/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data "$r/data" "$a/processed"
python3 bench/trust/rename.py "$r/data"
python3 bench/trust/overlap.py "$r/data"
diff -qr "$r/data" "$a/data"
```

The processed folder includes the earlier Gutenberg subset from the v0.5 transfer panel. curate.py documents the rejected TinyStories preprocessing. It is not the main corpus generator. Keep the local data archive private.

## Rust only

Run from the extracted source, after copying the inputs and setting O and CARGO_TARGET_DIR as above. Use a fresh output folder. LABEL is an output path. The observation command takes at most 512 documents of 64 words. The fit uses at most 16,384 full stories and the fixed calibration and evaluation sets. Use a bounded caller for each job.

```sh
export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1
NATIVE_OUT="$O/trust" bash bench/trust/build.sh
for s in smoke cal screen other_test other_disjoint_test test; do
  "$O/trust" observe "$O" "$s" full
done
for m in cut reverse; do "$O/trust" observe "$O" test "$m"; done
for n in 64 256 1024 4096 16384; do
  for seed in 1061 2039 4093;do
    if test "$n" = 16384 && test "$seed" != 1061;then continue;fi
    "$O/trust" fit "$O" "$n" "$seed" test "$O/runs/$n-$seed.jsonl"
  done
done
```

The shared v0.5 source is included as a private module for its native session shell and spell access. Its older main is never invoked. QLM graph observations are prepared once per story split and verified by independent replay. These caches are ephemeral sufficient statistics for this terminal event loss, and do not support other downstream queries. Never use untrusted or stale population/graph combinations. Reproduce from clean inputs. The driver bounds each Rust invocation. Rebuilding the same size with another seed permutes only the selected bank membership. Each sample is sorted back into corpus order. At maximum size all orders coincide.

## Receipt schema

In graph files each row is a JSON list with story index, position, local surface ID, three short-memory probabilities, eight direct probabilities, eight residual fractions, eight witness classes, recurrence flag and ordered witness triples per address. Triples contain query, source and destination node IDs. Header and exact inputs plus each traced position support replay.

Each runs file starts with corpus metadata, weights, raw trust evidence, training and held losses. Arrays of metrics give word bits, mean novelty forecast, novelty bits, Brier score, total known-word bits and total novel-word bits. Each subsequent row is group, true novelty, residual spelling mass, 15 probabilities, eight witness classes, alternate spelling probabilities and pairs of word loss and novelty forecast. Column order is byte spelling, global orders 1/2/4, local 1/2/4 and eight native occurrence reads (0,1,8,9,16,18,24,27). Treatment order is LABELS in learn.rs followed at maximum size by memory and graph for 16, 64 and 256 gate stories. The frozen estimates are research receipts. They are not checkpoint sections. Never feed either oracle output to the learner.

## Cost comparator

Use a released checkout of Knotrail at the pinned commit for the optional compute build. The timed run used v0.4 and v0.5 archived probe and flat binaries, checked by digest. Rebuild as follows in a separate target. The timing protocol records whole-process peak RSS (bytes on macOS), graph setup, probe, cold execution and restoration checks. The graph and flat setup scopes differ. No support for a generic compiled plan is assumed.

```sh
mkdir "$O/timing";cp -R "$a/columns" "$O/"
export KTARGET="$r/kt" K=/absolute/path/to/pinned/knotrail
NATIVE_OUT="$O/spec" bash bench/uncertainty/speculate.sh
d="$CARGO_TARGET_DIR/release/deps";set -- "$d"/libserde_json-*.rlib
rustc --edition 2021 -C opt-level=2 -L "dependency=$d" --extern serde_json="$1" bench/identity/flat.rs -o "$O/flat"
python3 bench/trust/prepared.py "$O" "$O/spec" "$O/flat" > "$O/verify/cost"
```

## Replication and retrospective tests

Run the fresh challenge after the main run. REPLICATION.md states the secondary design. All sizes use the frozen raw input. The second cohort uses validation stories 289–544 among eligible stories. Instead of running second.py, copy the second cohort's test.txt and test.ids from the artifact if Parquet is not available. To compute its additional bigram, challenge.rs reconstructs local IDs in the same order from the input and checks them against observed rows. It uses only the prefix and a supplied lower discount. Contrasts refit the same weights after replacing or omitting columns.

```sh
mkdir -p "$O/second/data" "$O/second/graph"
cp -R "$O/header" "$O/second/header"
cp "$O/data/"{cal,pool}.txt "$O/second/data/"
cp "$a/second/data/"test.{txt,ids} "$O/second/data/"
cp "$O/graph/cal.full" "$O/second/graph/"
"$O/trust" observe "$O/second" test full
bash bench/trust/second.sh
python3 bench/trust/contrast.py "$O"
bash bench/trust/revisit.sh
bash bench/trust/offset.sh
```

The separately compiled revisit.rs exposes private v0.5 benchmark functions through a second scope. Its narrowly documented duplicate-module lint exception prevents editing prior benchmarks. The previous main is never executed. It first checks the original order-2 likelihoods, then replaces address 24 with a 0.01-discount bigram and refits the v0.5 mixtures. Rows in revisit.jsonl give memory, graph, address 0 alone with memory, memory plus low-discount bigram, that stronger comparator plus seven addresses, plus four aligned addresses instead, disabled graph with original weights, all-or-none oracle, and independent per-address oracle. Warm and pooled spelling scores use the same held examples.

offset.rs is a post hoc equivalence audit. It uses QLM ExactMemory to compute conditional pair frequencies separately along each stride. It checks full test, calibration, suppression, cross-domain and second cohort traces, and all seven old word streams. The first test row is primary, the second test row is replication. In TinyStories the direct and residual masses are separate. Old word records have only the joined probability. No output from any diagnostic enters the learning run.

The process timing driver records native preparation, fresh and speculative execution and a flat Rust comparison. A prepared-plan backend is outside the pinned engine. Do not label these runs as a compiled-plan test.

influence.sh takes only stored outcomes after the run. Use bash bench/trust/influence.sh to evaluate uniform attenuation at six fixed values and the endpoint derivative. It cannot select a treatment for training. Its output is influence.jsonl.
