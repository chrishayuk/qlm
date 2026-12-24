#!/bin/bash
# Run immediately after the isolated workspace release build, before test builds.
set -euo pipefail
q=${1:?expected absolute qualify archive}
out=${2:?expected fresh output directory}
mkdir "$out"
shopt -s nullglob
# Cargo 1.101 separates dependency artifacts by package and build hash.
dirs=(target/release/build/*/*/out)
if [[ -d target/release/deps ]]; then
    dirs+=(target/release/deps)
fi
if [[ ${#dirs[@]} == 0 ]]; then
    echo "No release dependency directories found" >&2
    exit 1
fi
args=()
for dir in "${dirs[@]}"; do
    args+=(-L "dependency=$dir")
done
for crate in qlm_block qlm_format qlm_wgraph serde_json rayon; do
    files=()
    for dir in "${dirs[@]}"; do
        files+=("$dir"/lib"$crate"-*.rlib)
    done
    if [[ ${#files[@]} != 1 || ! -f "${files[0]}" ]]; then
        echo "Expected one release library for $crate, found ${#files[@]}" >&2
        exit 1
    fi
    args+=(--extern "$crate=${files[0]}")
    shasum -a 256 "${files[0]}" >>"$out/inputs"
done
rustc --edition 2021 -O "${args[@]}" tests/release/story.rs -o "$out/story"
items="$q/bench-run-20261221/data/items/tinystories.jsonl"
shasum -a 256 "$out/story" "$items" >>"$out/inputs"
"$out/story" "$q/run-20261221/final/del4-native-1" "$items" 2 >"$out/A.story"
cmp "$out/A.story" "$q/native2-20261222/delivery/matrix/A.story"
shasum -a 256 "$out/A.story"
