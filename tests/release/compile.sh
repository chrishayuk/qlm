#!/bin/bash
# compile.sh NAME OUT: tests/release/NAME.rs against the libraries of the workspace's release build, as OUT/NAME.
# Cargo says which files those are, and builds nothing when that build is there. OUT/inputs gets each one's digest.
set -euo pipefail
name=${1:?expected a program of tests/release}
out=${2:?expected an output directory}
cargo build --workspace --release --locked --lib --bins --message-format=json |
    python3 -B tests/release/libraries.py "$out/inputs" >"$out/$name.arguments"
rustc --edition 2021 -O "@$out/$name.arguments" "tests/release/$name.rs" -o "$out/$name"
