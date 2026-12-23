#!/usr/bin/env bash
# Run from a QLM checkout. Only test modules in a disposable export are extended.
set -euo pipefail
rev=$(git rev-parse --verify --end-of-options "${1:?engine revision}^{commit}")
out=${2:?new output directory}
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
out=$(cd "$out" && pwd)
mkdir "$out/src"
git archive "$rev" | tar -x -C "$out/src"
echo "$rev" > "$out/commit"
cd "$out/src"
root=crates/qlm-block
extend_test() {
  test -f "$1"
  printf '\n' >> "$1"
  cat "$here/$2.rs" >> "$1"
}
extend_test "$root/tests/address_gate.rs" kind
extend_test "$root/tests/address_gate.rs" mass
extend_test "$root/src/occurrence/reuse_tests.rs" runs
extend_test "$root/src/occurrence/reuse_tests.rs" reuse
extend_test "$root/src/occurrence/reuse_tests.rs" bridge
extend_test "$root/src/clause_read/tests.rs" selected
extend_test "$root/src/cycle/selection/two_step.rs" branches
extend_test "$root/src/fit/reuse/loss.rs" loss
export CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$out/target"
# A prediction fingerprint cannot distinguish live text parsing from lexical
# lookup. Check graph edits and their replay independently of the 904 rows.
cargo test -j 1 --locked --offline -p qlm-block --test address_gate \
  lexical_kind_follows_the_graph_token_including_after_the_frame \
  -- --exact > "$out/lexical.log" 2>&1 || {
  tail -30 "$out/lexical.log" >&2
  exit 1
}
grep -q 'test result: ok. 1 passed; 0 failed; 0 ignored;' "$out/lexical.log"
for pass in first repeat; do
  cargo test -j 2 --locked --offline -p qlm-block --lib --test address_gate delivery_ \
    -- --test-threads=1 --nocapture > "$out/$pass.log" 2>&1 || {
    tail -30 "$out/$pass.log" >&2
    exit 1
  }
  sed -E 's/^test [^ ]+ \.\.\. //' "$out/$pass.log" | grep -E '^(B[0-9]+|RULES) ' > "$out/$pass.rows"
done
cd "$out"
cmp first.rows repeat.rows
for pair in B2:192 B26:480 B28:84 B3:16 B4:75 B5:33 RULES:24; do
  name=${pair%:*}
  grep "^$name " first.rows > "$name.rows"
  test "$(wc -l < "$name.rows")" -eq "${pair#*:}"
done
shasum -a 256 B*.rows RULES.rows
shasum -a 256 -c "$here/baseline.sha256"
