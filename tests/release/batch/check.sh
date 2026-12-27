#!/bin/bash
# Replay identical supplied-route captures against two immutable exports.
set -euo pipefail
base=$(git rev-parse --verify --end-of-options "${1:?base}^{commit}")
candidate=$(git rev-parse --verify --end-of-options "${2:?candidate}^{commit}")
out=${3:?new output directory}
: "${QLM_HOME:?require cached bc and fr}"
mkdir "$out"
out=$(cd "$out" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
export CARGO_PROFILE_TEST_DEBUG=0 QLM_OFFLINE=1
unset CARGO_TARGET_DIR
for tag in base candidate; do
    rev=$base
    if [[ "$tag" == candidate ]]; then rev=$candidate; fi
    root="$out/$tag"
    mkdir "$root"
    git archive "$rev" | tar -xf - -C "$root"
    echo "$rev" >"$out/$tag.revision"
    cat "$here/capture.rs" >>"$root/crates/qlm-block/tests/token_graph.rs"
    (cd "$root"; cargo test --locked --offline -j 2 -p qlm-block --test token_graph batch_capture -- --exact --nocapture) >"$out/$tag.log" 2>&1
    grep '^CAPTURE ' "$out/$tag.log" >"$out/$tag.rows"
    grep -q 'test result: ok. 1 passed; 0 failed' "$out/$tag.log"
    awk '{n+=$(NF-1)} END {exit !(NR==19 && n==13725)}' "$out/$tag.rows"
done
diff -u "$out/base.rows" "$out/candidate.rows"
echo "13,725 graph rows match the base"
cat "$here/refusal.rs" >>"$out/candidate/crates/qlm-block/tests/token_graph.rs"
(cd "$out/candidate"; cargo test --locked --offline -j 2 -p qlm-block --test token_graph batch_capture_refusal -- --exact --nocapture) >"$out/refused.log" 2>&1
grep -q 'test result: ok. 1 passed; 0 failed' "$out/refused.log"
grep '^REFUSED 8250$' "$out/refused.log"
