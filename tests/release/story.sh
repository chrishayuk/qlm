#!/bin/bash
# Run immediately after the isolated workspace release build, before test builds.
set -euo pipefail
q=${1:?expected absolute qualify archive}
out=${2:?expected fresh output directory}
mkdir "$out"
deps=target/release/deps
args=()
for crate in qlm_block qlm_format qlm_wgraph serde_json rayon; do
    files=("$deps"/lib"$crate"-*.rlib)
    test "${#files[@]}" = 1 && test -f "${files[0]}" || exit 1
    args+=(--extern "$crate=${files[0]}")
    shasum -a 256 "${files[0]}" >>"$out/inputs"
done
rustc --edition 2021 -O -L dependency="$deps" "${args[@]}" tests/release/story.rs -o "$out/story"
items="$q/bench-run-20261221/data/items/tinystories.jsonl"
shasum -a 256 "$out/story" "$items" >>"$out/inputs"
"$out/story" "$q/run-20261221/final/del4-native-1" "$items" 2 >"$out/A.story"
cmp "$out/A.story" "$q/native2-20261222/delivery/matrix/A.story"
shasum -a 256 "$out/A.story"
