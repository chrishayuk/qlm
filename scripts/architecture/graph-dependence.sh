#!/bin/sh
# Run from the repository root. Only Rust scores predictions.
set -eu
export LC_ALL=C
out=${1:?expected a new results directory}
mkdir "$out"
population=bench/graph-dependence-001/population.tsv
git rev-parse HEAD > "$out/revision"
rustc -Vv > "$out/compiler"
shasum -a 256 "$population" crates/qlm-block/tests/dependence/*.rs \
    crates/qlm-block/tests/compose_numeric.rs crates/qlm-block/tests/compose_sections.rs \
    crates/qlm-block/tests/cases/graph_edit.rs crates/qlm-block/tests/cases/d2_reuse.rs > "$out/sources.sha256"
cargo test --release --locked -p qlm-block --test compose_sections --test compose_numeric \
    graph_dependence_001 -- --nocapture --test-threads=1 > "$out/run.log" 2>&1 || {
    cat "$out/run.log" >&2
    exit 1
}
sed -n 's/^.*GD001 \({.*}\)$/\1/p' "$out/run.log" > "$out/results.jsonl"
sed -n 's/.*"case":"\([^"]*\)".*/\1/p' "$out/results.jsonl" | sort > "$out/cases"
cut -f1 "$population" | sort > "$out/expected"
diff -u "$out/expected" "$out/cases"
shasum -a 256 "$out/results.jsonl" > "$out/complete.sha256"
