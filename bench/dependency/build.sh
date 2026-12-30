set -euo pipefail
sed 's|bench/identity/main.rs|bench/dependency/main.rs|' bench/identity/build.sh |bash
