#!/bin/bash
# compile.sh NAME OUT: tests/release/NAME.rs against the libraries of the workspace's release build, as OUT/NAME.
# Run it right after that build. OUT/inputs gets the digest of each library.
set -euo pipefail
name=${1:?expected a program of tests/release}
out=${2:?expected an output directory}
shopt -s nullglob
# Cargo 1.101 separates dependency artifacts by package and build hash.
built=${CARGO_TARGET_DIR:-target}/release
dirs=("$built"/build/*/*/out)
if [[ -d $built/deps ]]; then
    dirs+=("$built/deps")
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
rustc --edition 2021 -O "${args[@]}" "tests/release/$name.rs" -o "$out/$name"
