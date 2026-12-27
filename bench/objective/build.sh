#!/bin/bash
set -eu
: "${NATIVE_OUT:?specify unused output file}"
# Reuse the sibling's locked workspace linker and change only its source path.
sed 's|bench/native-learner/main.rs|bench/objective/main.rs|' bench/native-learner/build.sh | bash
