#!/bin/bash
set -euo pipefail
: "${NATIVE_OUT:?}" "${CARGO_TARGET_DIR:?}"
if [[ "${LINK_ONLY:-0}" != 1 ]];then
 cargo build --offline --locked --release -j1 -p qlm-block
fi
d="$CARGO_TARGET_DIR/release/deps"
args=()
for name in qlm_wgraph qlm_block qlm_format serde_json; do
 set -- "$d/lib$name"-*.rlib
 test "$#" = 1 && test -f "$1" || { echo "require isolated $name";exit 1; }
 args+=(--extern "$name=$1")
done
"${DRIVER:-rustc}" ${HARNESS:-} --edition=2021 -Dwarnings -C opt-level=2 -L "dependency=$d" "${args[@]}" bench/identity/main.rs -o "$NATIVE_OUT"
