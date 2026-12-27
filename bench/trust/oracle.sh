#!/bin/bash
set -euo pipefail
: "${O:?}" "${B:?}" "${CARGO_TARGET_DIR:?}"
d="$CARGO_TARGET_DIR/release/deps"
set -- "$d"/libserde_json-*.rlib
test "$#" = 1
clippy-driver --edition 2021 -Dwarnings -C opt-level=2 -L "dependency=$d" --extern serde_json="$1" bench/trust/oracle.rs -o "$O/oracle"
"$O/oracle" "$B" >"$O/ceiling.jsonl"
