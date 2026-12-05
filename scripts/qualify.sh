#!/usr/bin/env bash
# Qualify a revision of the engine: formatting, all-target clippy, the full workspace tests, and every
# numerical parity suite against the Python reference. Every step's full output goes to a log; the
# script stops at the first failing step and exits non-zero, so a failure is never hidden by
# filtering. A summary line per step is printed.
#
#   scripts/qualify.sh [LOG_DIR]
#
# Environment: PY (a Python with numpy; default python3), QLM_RESEARCH (the q-lm checkout the
# parity suites read), CARGO_TARGET_DIR (optional; use a separate one so binaries used by running
# jobs are not replaced). Bound the whole run from outside: perl -e 'alarm 3600; exec @ARGV' ...
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${PY:-python3}
LOG_DIR=${1:-target/qualify}
TARGET=${CARGO_TARGET_DIR:-target}
mkdir -p "$LOG_DIR"
export PYO3_PYTHON=${PYO3_PYTHON:-$PY}

step() {
    local name=$1
    shift
    local log="$LOG_DIR/$name.log"
    local start=$SECONDS
    if "$@" >"$log" 2>&1; then
        echo "PASS $name ($((SECONDS - start))s)"
    else
        local code=$?
        echo "FAIL $name (exit $code); last lines of $log:"
        tail -20 "$log"
        exit "$code"
    fi
}

REV=$(git rev-parse HEAD)
tree() { { git status --porcelain; git diff HEAD; } | shasum | cut -c1-16; }
TREE=$(tree)
DIRTY=$([ -z "$(git status --porcelain)" ] || echo ' (dirty)')
echo "revision $REV$DIRTY"
step fmt cargo fmt --all --check
step clippy cargo clippy --release --all-targets -- -D warnings
step test cargo test --release
grep -E '^test result' "$LOG_DIR/test.log" |
    awk '{p += $4; f += $6} END {print "  tests: " p " passed, " f " failed"}'
step build cargo build --release -p qlm-python -p qlm-cli

EXT="$LOG_DIR/ext"
mkdir -p "$EXT"
cp "$TARGET/release/libqlm.dylib" "$EXT/qlm.so" 2>/dev/null || cp "$TARGET/release/libqlm.so" "$EXT/qlm.so"
# the installable package (qlm/ with the engine as qlm/_engine), which every suite imports: its
# re-exports are the research API, so the suites also check that compatibility
PKG="$LOG_DIR/pkg"
rm -rf "$PKG" && mkdir -p "$PKG"
cp -R crates/qlm-python/python/qlm "$PKG/qlm"
cp "$EXT/qlm.so" "$PKG/qlm/_engine.so"
for t in python/tests/test_*.py; do
    step "$(basename "$t" .py)" env PYTHONPATH="$PKG" "$PY" "$t"
done
# the checkout must not have moved under the run (a branch switch or an edit would qualify a mixture)
if [ "$(git rev-parse HEAD)" != "$REV" ] || [ "$(tree)" != "$TREE" ]; then
    echo "FAIL the checkout changed during the run; nothing is qualified"
    exit 1
fi
echo "QUALIFIED $REV$DIRTY"
