#!/bin/bash
# Diagnostic only. Run from repository root with a new disposable directory.
set -euo pipefail
rev=$(git rev-parse --verify --end-of-options "${1:?expected review commit}^{commit}")
dir=${2:?expected empty destination}
mkdir "$dir"
dir=$(cd "$dir" && pwd)
git archive "$rev" | tar -xf - -C "$dir"
fixture="$dir/crates/qlm-block/tests/cases/slot_identity_sets.rs"
test -f "$fixture"
printf '\n' >>"$fixture"
cat tests/release/lifecycle.rs >>"$fixture"
echo "$rev"
shasum -a 256 tests/release/lifecycle.rs "$fixture"
(
    cd "$dir"
    export CARGO_TARGET_DIR="$dir/target" CARGO_PROFILE_TEST_DEBUG=0
    cargo test --locked --offline -j 1 -p qlm-block --test compose_sections \
        slot_identity_sets::delivery_binding_direction -- --exact > direction.log
    grep -q 'test result: ok. 1 passed; 0 failed; 0 ignored' direction.log
    for run in trace cold; do
        cargo test --locked --offline -j 1 -p qlm-block --test compose_sections \
            slot_identity_sets::late_resolution_probe -- --nocapture --exact >"$run.log"
        grep -q 'test result: ok. 1 passed' "$run.log"
        sed -n 's/^.*CASE //p' "$run.log" >"$run.jsonl"
    done
)
python3 -B tests/release/lifecycle.py "$dir"
shasum -a 256 "$dir/"*.jsonl
