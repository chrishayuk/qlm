#!/usr/bin/env bash
# Standalone macOS reference in a fresh directory. The frozen engine is unchanged.
set -euo pipefail
out=${1:?fresh directory}
train=${2:?pinned training stream}
mkdir "$out"
mkdir "$out/base"
git archive 5d0161a48ac21c2092b014fef49d4ab4594c7415 Cargo.toml Cargo.lock crates examples | tar -xf - -C "$out/base"
crate=crates/qlm-lexical
cp "$crate/fixtures/authority.txt" "$out/base/$crate/fixtures/"
# Adapt only the harness to the earlier public single-withdrawal interface.
sed -e 's/let next = m.edit_verified(.*$/let next = Model::set_span_with(\&db, \&pin, b"un", false, \&cancel)?;/' \
    -e 's/m.withdrawals(), \[b"un".to_vec()\]/m.withdrawn(), Some(b"un".as_slice())/' \
    "$crate/examples/native_scale.rs" > "$out/base/$crate/examples/native_scale.rs"
(cd "$out/base" && CARGO_TARGET_DIR="$PWD/target" cargo build --release --locked -p qlm-lexical --example native_scale)
python3 -B scripts/qualify/native-lexical/scale.py "$out/base/target/release/examples/native_scale" "$train" "$out/run" 100000
