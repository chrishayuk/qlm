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
for crate in qlm_block serde_json rayon; do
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
# DEL4 native 1 as a saved revision, and the name its checkpoint had when these scores were recorded
revision=71959c43d768260a799585eb2d3355e0e72c2d352760ab2ec542f015b0a41bcc
recorded=d551bac50c11cc6148c335a0dbe4ad9f513e04fd1d3abc6f7113d68b30231a45
"$out/story" "$q/revisions-20261230/native/model.qlm@$revision" "$items" 2 >"$out/scored"
grep -q "\"id\":\"$revision\"" "$out/scored"
sed "s/\"id\":\"$revision\"/\"id\":\"$recorded\"/" "$out/scored" >"$out/A.story"
cmp "$out/A.story" "$q/native2-20261222/delivery/matrix/A.story"
shasum -a 256 "$out/A.story"
