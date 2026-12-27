#!/bin/bash
set -euo pipefail
: "${NATIVE_OUT:?}"
sed -e 's|bench/native-learner/main.rs|bench/uncertainty/allocation.rs|' -e 's|qlm_api qlm_block|qlm_api qlm_wgraph qlm_block|' bench/native-learner/build.sh | bash
