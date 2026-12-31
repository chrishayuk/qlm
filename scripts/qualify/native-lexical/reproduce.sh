#!/usr/bin/env bash
# Run from this branch with an unmodified checkout of the baseline as argument.
set -euo pipefail
base=${1:?path to baseline checkout}
test "$(git -C "$base" rev-parse HEAD)" = 5d0161a48ac21c2092b014fef49d4ab4594c7415
git -C "$base" diff --exit-code HEAD -- crates Cargo.toml Cargo.lock examples/data/vocabulary.txt
cmp "$base/examples/data/vocabulary.txt" examples/data/vocabulary.txt
dir=scripts/qualify/native-lexical
mkdir -p target
out=$(mktemp -d "$PWD/target/graph.XXXXXXXX")
echo "$out"
for version in baseline native; do
    root=$PWD
    if [ "$version" = baseline ]; then root=$base; fi
    export CARGO_TARGET_DIR="$out/$version"
    (cd "$root" && cargo build --locked --release -p qlm-api --features foundation2)
    rustc --edition 2021 -O -Dwarnings "$dir/driver.rs" \
        --extern "qlm_api=$CARGO_TARGET_DIR/release/libqlm_api.rlib" \
        -L "dependency=$CARGO_TARGET_DIR/release/deps" -o "$out/$version.run"
    python3 -B "$dir/measure.py" "$out/$version.run" "$out/$version.json" 100 1000 10000 100000
done
python3 -B "$dir/compare.py" "$out/baseline.json" "$out/native.json"

if [ "$#" = 3 ]; then
    python3 -B "$dir/natural.py" "$2" "$3" "$out/baseline.run" "$out/native.run"
    python3 -B "$dir/compare.py" "$out/baseline.run.natural.json" "$out/native.run.natural.json"
fi
