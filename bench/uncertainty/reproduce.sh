#!/bin/bash
# Input directory is the extracted v0.4 artifact. Output must not exist.
set -euo pipefail
: "${K:?pinned Knotrail checkout}" "${CARGO_TARGET_DIR:?new Cargo directory}" "${KTARGET:?new Knotrail directory}"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 RUST_TEST_THREADS=1
test "$#" = 2
a=$1
d=$2
s=bench/uncertainty
mkdir "$d"
NATIVE_OUT="$d/amb" bash "$s/build.sh"
NATIVE_OUT="$d/spec" bash "$s/speculate.sh"
export LINK_ONLY=1
NATIVE_OUT="$d/choose" bash "$s/allocation.sh"
NATIVE_OUT="$d/objective" bash bench/objective/build.sh
HARNESS=--test NATIVE_OUT="$d/tests" bash "$s/build.sh"
"$d/tests"
python3 "$s/panel.py" "$d/amb" "$a/headers" "$a/inputs/corpus" "$d/main" >"$d/main.log"
python3 "$s/recent.py" "$d/amb" "$a/headers" "$a/inputs/corpus" "$d/recent" >"$d/recent.log"
python3 "$s/stats.py" "$d" >"$d/stats.txt"
python3 "$s/challenge.py" "$d/amb" "$a/headers" "$a/inputs/corpus" "$d/main" "$d/challenge" >"$d/challenge.log"
python3 "$s/diagnostics.py" "$d/amb" "$a/inputs" "$a/headers" "$d/main" "$d/diagnostics" >"$d/diagnostics.log"
python3 "$s/wide.py" "$d/amb" "$a/inputs/corpus" "$d/recent" "$d/wide" >"$d/wide.log"
python3 "$s/audit.py" "$d" >"$d/audit.txt"
python3 "$s/spec.py" "$d/spec" "$d/main" "$d/probes" >"$d/probes.log"
mkdir "$d/allocation"
python3 "$s/cost_cases.py" "$d/objective" "$d/allocation" history >"$d/history.log"
"$d/choose" "$d/allocation" train
python3 "$s/cost_cases.py" "$d/objective" "$d/allocation" future >"$d/future.log"
"$d/choose" "$d/allocation" choose
python3 "$s/cost_score.py" "$d/allocation" >"$d/allocation.txt"
python3 "$s/compare.py" "$a" "$d"
