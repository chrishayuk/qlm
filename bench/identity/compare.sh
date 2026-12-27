#!/bin/bash
set -euo pipefail
: "${B:?}" "${CARGO_TARGET_DIR:?}" "${PROBE:?v04 native spec executable}"
d=$CARGO_TARGET_DIR/release/deps
set -- "$d"/libserde_json-*.rlib
test "$#" = 1
clippy-driver --edition 2021 -Dwarnings -C opt-level=2 -L "dependency=$d" --extern serde_json="$1" bench/identity/flat.rs -o "$B/flat"
for file in "$B"/columns/*.json; do
  stem=$(basename "$file")
  "$PROBE" "$file" 512 3 >"$B/probe/$stem"
  "$B/flat" "$file" "$B/probe/$stem" 3 >"$B/cached/$stem"
done
