# QLM experiments • v0.5

Isolated research only. Read DESIGN.md, PLAN.md and REVIEW.md. Rust owns the fit, observations, graph execution, mixture decisions and outcomes. Python curates source text, launches bounded commands, checks results and writes reports. No engine changes.

## Reproduction

Use the included research-source.tar.gz, Cargo.lock and inputs. Rust 1.98.0 and Python 3.12.2 were used on arm64 macOS. Cargo needs cached dependencies including Knotrail da17de7f90a6431fc90a43d95a83e1405257ef31. Populate the cache with cargo fetch --locked if necessary. Do not reuse an existing output folder. The header is the frozen anonymous width-64 QLM shell from the ambiguity archive. Its logits are never used in the experiment. The earlier bench/uncertainty/headers.sh can regenerate headers if required.

```sh
a=/absolute/path/to/qlm-native-identity-20261227
r=$(mktemp -d)
export CARGO_TARGET_DIR="$r/target" B="$r/out"
mkdir "$B" "$r/src"
cp -R "$a/inputs" "$a/header" "$B/"
tar -xf "$a/research-source.tar.gz" -C "$r/src"
cd "$r/src"
perl -e 'alarm 3600;exec @ARGV' bash bench/identity/reproduce.sh
python3 bench/identity/verify.py "$B"
cmp "$B/results.jsonl" "$a/results.jsonl"
```

Exact replay depends on the platform, compiler and math libraries. Timing, resource logs and build metadata can change. The original clean one-worker build requested qlm-cli and qlm-synth, which include qlm-block. The minimal reproduction target is qlm-block. The benchmark uses the same four Rust libraries in both cases. To link from a complete clean release build, use LINK_ONLY=1. For tests set HARNESS=--test DRIVER=clippy-driver NATIVE_OUT="$r/tests" and invoke the build script, then execute the harness.

## Direct Rust CLI

After building with NATIVE_OUT="$B/identity" bash bench/identity/build.sh, use a new output folder containing header and the seven curated .words files. This replays the acquisition and evaluation without Python.

```sh
for f in frankenstein moby_dick pride_and_prejudice; do
  "$B/identity" "$B/header" "$B/$f.words" "$B/$f.full" full 4096
done
"$B/identity" dev "$B" >"$B/training.jsonl"
for f in pg14668 pg15659 pg21 pg6685; do
  for m in full cut cheap fixed random none reverse; do
    "$B/identity" "$B/header" "$B/$f.words" "$B/$f.$m" "$m" 4096
  done
  cmp "$B/$f.full" "$B/$f.reverse"
done
"$B/identity" eval "$B" >"$B/results.jsonl"
```

The .words files preserve every retained surface. Observation records contain position, exact word, first-seen ID, class (0 new, 1 warm, 2 post-warm repeat), context, remaining spelling probability, 18 likelihoods, executed Read count, context depth and suffix support. Logs contain witness node IDs, slot bindings and counts. Each graph window ID is the document plus window start. Rows in results.jsonl start with gate parameters and schedule, then per-book statistics. Blocks are sums of loss over 128 outcomes. Context labels 0–7 combine four support categories with the previous word's local recurrence. Columns are spelling, all-history orders 1/2/4, 128/512/2048 order 4, live orders 1/2/4, then addresses 0/1/8/9/16/18/24/27. Schedule 8 means skip. Misassigned reverses the eight group rows. The fixed comparator always buys address zero at scheduled points. Random uses one deterministic position hash. It is a control, not a random-seed distribution.

## Independent cache comparator

Use the included v0.4 columns. The v0.4 probe requires a checkout of the pinned Knotrail revision, with compute enabled in a separate build. The timing exercise used its archived executable. Rebuild it with the earlier benchmark as follows.

```sh
export K=/absolute/path/to/knotrail KTARGET="$r/ktarget" PROBE="$r/spec"
mkdir "$B/probe" "$B/cached"
cp -R "$a/columns" "$B/"
NATIVE_OUT="$PROBE" bash bench/uncertainty/speculate.sh
bash bench/identity/compare.sh
python3 bench/identity/timing.py "$B"
```

Use a clean build target per dependency set. Probe identity comparisons use the exact winning column and the binary64 bit pattern of its loss. Warm flat paths omit graph provenance, revision tracking and general graph validation. Nothing in flat.rs participates in acquisition.
