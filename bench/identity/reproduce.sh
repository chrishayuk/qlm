#!/bin/bash
set -euo pipefail
: "${CARGO_TARGET_DIR:?absolute private target}" "${B:?empty output dir containing inputs and header}"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1
python3 bench/identity/prepare.py "$B" >"$B/curation.txt"
NATIVE_OUT="$B/identity" bash bench/identity/build.sh
python3 bench/identity/run.py "$B/identity" "$B" train >"$B/runtime-source"
python3 bench/identity/run.py "$B/identity" "$B" held >"$B/runtime-target"
