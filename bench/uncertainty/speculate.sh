#!/bin/bash
set -euo pipefail
: "${K:?pinned Knotrail checkout}" "${KTARGET:?isolated}" "${CARGO_TARGET_DIR:?}"
test "$(git -C "$K" rev-parse HEAD)" = da17de7f90a6431fc90a43d95a83e1405257ef31
if [[ "${LINK_ONLY:-0}" != 1 ]];then
 CARGO_TARGET_DIR="$KTARGET" cargo build --locked --offline --release -p knotrail --features compute --lib --manifest-path "$K/Cargo.toml"
fi
set -- "$CARGO_TARGET_DIR"/release/deps/libserde_json-*.rlib
test "$#" = 1
"${DRIVER:-rustc}" --edition 2021 -Dwarnings -C opt-level=2 -L "dependency=$KTARGET/release/deps" -L "dependency=$CARGO_TARGET_DIR/release/deps" --extern knotrail="$KTARGET/release/libknotrail.rlib" --extern serde_json="$1" bench/uncertainty/speculate.rs -o "${NATIVE_OUT:?}"
