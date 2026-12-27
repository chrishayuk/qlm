#!/bin/bash
set -euo pipefail
sed 's|bench/identity/main.rs|bench/trust/main.rs|' bench/identity/build.sh | bash
