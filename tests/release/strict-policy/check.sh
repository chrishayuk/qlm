#!/usr/bin/env bash
# Extend only test modules inside a fresh export. Keep compilation and
# both process outputs for inspection even if a baseline hash fails.
set -euo pipefail
revision=$(git rev-parse --verify --end-of-options "${1:?commit}^{commit}")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "${2:?new output directory}"
out=$(cd "$2" && pwd)
mkdir "$out/src"
git archive "$revision" | tar -xf - -C "$out/src"
printf '%s\n' "$revision" > "$out/commit"
cd "$out/src"
root=crates/qlm-block/src
append_control() {
    test -f "$root/$1"
    printf '\n' >> "$root/$1"
    cat "$here/$2.rs" >> "$root/$1"
}
append_control occurrence/reuse_tests.rs masses
append_control occurrence/reuse_tests.rs witnesses
append_control clause_read/tests.rs classes
export CARGO_TARGET_DIR="$out/target" CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0
export CARGO_TERM_COLOR=never
for pass in first repeat; do
    mkdir "$out/$pass"
    log="$out/$pass/output.log"
    perl -e 'alarm 600; exec @ARGV' cargo test --offline --locked -j 1 -p qlm-block \
        --lib retirement_policy_ -- --test-threads=1 --nocapture > "$log" 2>&1 || {
        tail -24 "$log" >&2
        exit 1
    }
    grep -q '^test result: ok. 5 passed; 0 failed; 0 ignored;' "$log"
    # The original digests include the test name on the first row of
    # each case. Preserve that prefix, order, and every emitted bit.
    awk -v dir="$out/$pass" '
        /^test / { file = "" }
        /^test occurrence::reuse::tests::retirement_policy_(masses|witnesses) / { file = "primary" }
        /^test occurrence::reuse::tests::retirement_policy_boundaries / { file = "boundary" }
        /^test clause_read::tests::retirement_policy_(classes|links) / { file = "classes" }
        file && /^(test |M |E |O |C |TOTAL )/ { print > (dir "/" file ".rows") }
    ' "$log"
done
for pair in primary:69 boundary:49 classes:2060; do
    file=${pair%:*}.rows
    test "$(wc -l < "$out/first/$file")" -eq "${pair#*:}"
    cmp "$out/first/$file" "$out/repeat/$file"
done
cd "$out/first"
grep '^TOTAL ' *.rows
shasum -a 256 -c "$here/baseline.sha256"
