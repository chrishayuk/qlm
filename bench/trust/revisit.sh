#!/bin/bash
set -euo pipefail
: "${O:?}" "${CARGO_TARGET_DIR:?}"
sed 's|bench/trust/main.rs|bench/trust/revisit.rs|' bench/trust/build.sh | LINK_ONLY=1 DRIVER=clippy-driver NATIVE_OUT="$O/revisit" bash
"$O/revisit" "$O/v05" >"$O/revisit.jsonl"
