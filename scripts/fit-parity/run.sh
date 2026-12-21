#!/bin/sh
# Compare `qlm fit` with the Python drivers it replaced, both on the same frozen bytes and settings.
#
#   sh scripts/fit-parity/run.sh POPULATION HELDOUT OUT [--slice STATS READOUT HELD] [--readout-maxiter N]
#
# POPULATION and HELDOUT are the folders of population-native-0-a1.json (sha256 a753a386...) and
# population-heldout-x1-a1.json (58d253d6...) with their text and .story files. OUT must not exist.
#
# Needs: Rust, python3 with numpy, maturin, git history to e324a565, and AC power (the drivers refuse without it).
# JOBS sets the build's cargo jobs (default 4).
#
# A slice takes minutes. A small one does not converge in the drivers' 300 readout iterations, so give both sides more:
#   --slice 3000 800 4500 --readout-maxiter 4000
# WITHOUT --slice THIS IS A HEAVY FIT. It runs two whole fits, one after the other. The recorded base fit took about
# 70 minutes at 3.45 GB and the composition 11.7 GB (docs/architecture/native-acquisition.md). Plan for three hours,
# 16 GB free and a machine with no other fit on it, under the machine's own fit scheduler where it has one. The
# drivers fail if the readout does not converge in 300 iterations; give --readout-maxiter to raise it for both sides.
set -eu
jobs=${JOBS:-4}
REFERENCE=e324a565
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
tree="$work/reference"
trap 'git -C "$root" worktree remove --force "$tree" 2>/dev/null || true; rm -rf "$work"' EXIT
git -C "$root" worktree add --detach "$tree" "$REFERENCE"
python3 -m venv --system-site-packages "$tree/.venv"
(cd "$tree/crates/qlm-python" && VIRTUAL_ENV="$tree/.venv" PATH="$tree/.venv/bin:$PATH" maturin develop --release --locked -j "$jobs")
(cd "$root" && cargo build --release --locked -j "$jobs" -p qlm-cli)
"$tree/.venv/bin/python" -B "$root/scripts/fit-parity/compare.py" "$tree" "${CARGO_TARGET_DIR:-$root/target}/release/qlm" "$@"
