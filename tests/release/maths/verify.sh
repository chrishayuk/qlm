#!/usr/bin/env bash
# Run in a disposable source archive, with the candidate's Cargo.lock.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
if [[ $# != 2 ]]; then
    echo "usage: bash verify.sh {quantity|d4|negative|committed} REVISION" >&2
    exit 2
fi
case "$1" in
    quantity) suite=compose_numeric; fixture=graph_edit; cases=4; name=maths_logged_quantity_replay ;;
    d4) suite=compose_sections; fixture=slot_identity_sets; cases=33; name=maths_late_resolution ;;
    committed) suite=compose_numeric; fixture=graph_edit; cases=9; name=maths_protect_committed_repoint ;;
    negative) suite=compose_sections; fixture=slot_identity_sets; cases=5; name=maths_unlogged_bind_negative ;;
    *) echo "unknown control: $1" >&2; exit 2 ;;
esac
rev=$(git rev-parse --verify --end-of-options "$2^{commit}")
echo "candidate $rev"
rustc -Vv
shasum -a 256 verify.sh "$1.rs"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git -C "$(git rev-parse --show-toplevel)" archive "$rev" | tar -xf - -C "$work"
testfile="$work/crates/qlm-block/tests/cases/$fixture.rs"
test -f "$testfile"
printf '\n' >> "$testfile"
cat "$1.rs" >> "$testfile"
cd "$work"
export CARGO_TARGET_DIR="$work/target"
export CARGO_PROFILE_TEST_DEBUG=0
for pass in 1 2; do
    cargo test --offline --locked -j 1 -p qlm-block --test "$suite" \
        "::$name" -- --nocapture --test-threads=1 | tee "$pass.log"
    grep -q 'test result: ok. 1 passed' "$pass.log"
    sed -n 's/^.*CASE /CASE /p' "$pass.log" > "$pass.records"
    test "$(wc -l < "$pass.records")" -eq "$cases"
done
cmp 1.records 2.records
shasum -a 256 1.records
if [[ $1 == negative ]]; then
    echo 'Expected divergence reproduced. This does not pass reference-bearing replay.'
fi
