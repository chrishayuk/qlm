#!/bin/bash
set -eu
: "${CARGO_TARGET_DIR:?give an isolated absolute build directory}"
if [[ "${LINK_ONLY:-0}" != 1 ]]; then cargo build -j1 --offline --locked --release -p qlm-cli -p qlm-synth; fi
d="$CARGO_TARGET_DIR/release"
args=()
for name in qlm_api qlm_block qlm_synth qlm_store qlm_format qlm_program qlm_alu serde_json; do
  set -- "$d"/deps/lib"$name"-*.rlib
  test "$#" = 1 && test -f "$1" || { echo "need clean target for $name" >&2; exit 1; }
  args+=(--extern "$name=$1")
done
"${DRIVER:-rustc}" ${HARNESS:-} --edition=2021 -Dwarnings -C opt-level=2 -L "dependency=$d/deps" "${args[@]}" bench/native-learner/main.rs -o "${NATIVE_OUT:-$d/native-fit}"
