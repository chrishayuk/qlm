#!/bin/bash
set -euo pipefail
: "${CARGO_TARGET_DIR:?}" "${O:?}"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1
NATIVE_OUT="$O/trust" DRIVER=clippy-driver bash bench/trust/build.sh
LINK_ONLY=1 NATIVE_OUT="$O/tests" HARNESS=--test DRIVER=clippy-driver bash bench/trust/build.sh
"$O/tests" >"$O/verify/tests"
B="$O/v05" bash bench/trust/oracle.sh
python3 bench/trust/run.py "$O" prepare >"$O/verify/prepare"
python3 bench/trust/run.py "$O" qualify >"$O/verify/qualify"
bash bench/trust/headroom.sh
python3 bench/trust/audit.py "$O" |tee "$O/verify/audit"
