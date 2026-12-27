#!/bin/bash
# Run at the repository root with pinned dependencies in the local Cargo cache.
set -euo pipefail
: "${CARGO_TARGET_DIR:?new isolated Cargo output}"
test "$#" = 2 || { echo "Usage: $0 ABS_ARTIFACT_DIR ABS_NEW_OUTPUT";exit 2; }
a=$1
r=$2
mkdir "$r"
export CARGO_BUILD_JOBS=1 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_OPT_LEVEL=1 RAYON_NUM_THREADS=1 RUST_TEST_THREADS=1
s=bench/objective
NATIVE_OUT="$r/obj" bash "$s/build.sh"
export LINK_ONLY=1
HARNESS=--test NATIVE_OUT="$r/tests" bash "$s/build.sh"
"$r/tests"
NATIVE_OUT="$r/fit" bash bench/native-learner/build.sh
rustc --edition 2021 -Dwarnings "$s/ngram.rs" -o "$r/ngram"
python3 "$s/run.py" "$r/obj" "$r/final"
python3 "$s/stats.py" "$r/final" |tee "$r/stats.txt"
python3 "$s/run.py" "$r/obj" "$r/open" open
python3 "$s/open_stats.py" "$r/open" |tee "$r/open_stats.txt"
python3 "$s/matched.py" "$r/fit" "$a/inputs/v01" "$r/matched" |tee "$r/matched.txt"
python3 "$s/match_score.py" "$a/inputs" "$r/matched" "$CARGO_TARGET_DIR/release/qlm" |tee "$r/match_score.txt"
python3 "$s/end.py" "$a/inputs/books" |tee "$r/end.jsonl"
python3 "$s/prose.py" "$a/inputs" "$r/language" "$r/obj" "$CARGO_TARGET_DIR/release/qlm" "$r/fit" "$r/ngram" |tee "$r/prose.log"
python3 "$s/exposure.py" "$a/inputs" "$r/sliding" "$r/obj" |tee "$r/exposure.log"
python3 "$s/compare.py" "$a" "$r" final open language sliding
python3 "$s/rebuilt.py" "$a" "$r" "$r/fit"
