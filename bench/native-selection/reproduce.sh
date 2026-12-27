#!/bin/bash
# Run from the QLM checkout root. Inputs are the frozen bank and the original prose sources.
set -eu
: "${CARGO_TARGET_DIR:?isolated Cargo target}"
test "$#" = 3 || { echo "usage: $0 ABS_BANK ABS_CORPUS ABS_NEW_DIR" >&2;exit 2; }
export PYTHONDONTWRITEBYTECODE=1 CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_BUILD_JOBS=1
mkdir "$3"
export NATIVE_OUT="$3/fit"
bash bench/native-learner/build.sh
cli=$CARGO_TARGET_DIR/release/qlm
scripts=bench/native-selection
python3 "$scripts/run.py" "$NATIVE_OUT" "$cli" "$1" "$3/train" >"$3/progress"
python3 "$scripts/score.py" "$NATIVE_OUT" "$cli" "$1" "$3/train"
python3 "$scripts/summary.py" "$3" >"$3/summary.txt"
mkdir "$3/challenge"
python3 "$scripts/challenge.py" "$NATIVE_OUT" "$cli" "$1" "$3/challenge/stress" >"$3/challenge/progress"
python3 "$scripts/score.py" "$NATIVE_OUT" "$cli" "$1" "$3/challenge/stress"
python3 "$scripts/challenge_summary.py" "$3/challenge"
python3 "$scripts/prose.py" "$cli" "$2" "$3/books" >"$3/books.log"
python3 "$scripts/vocab.py" "$NATIVE_OUT" "$cli" "$1" "$3" >"$3/vocab.log"
python3 "$scripts/audit.py" "$cli" "$3" >"$3/audit.log"
