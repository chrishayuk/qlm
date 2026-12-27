#!/bin/bash
set -euo pipefail
: "${O:?}" "${CARGO_TARGET_DIR:?}"
sed 's|bench/trust/main.rs|bench/trust/offset.rs|' bench/trust/build.sh | LINK_ONLY=1 DRIVER=clippy-driver NATIVE_OUT="$O/offset" bash
"$O/offset" "$O" >"$O/offset.jsonl"
