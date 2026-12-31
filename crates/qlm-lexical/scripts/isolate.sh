#!/usr/bin/env bash
# Run from the workspace root. The destination must not exist.
set -euo pipefail
root="${1:?supply a new standalone workspace path}"
mkdir "$root"
mkdir "$root/crates"
cp -R crates/qlm-lexical "$root/crates/"
# Retain only the metadata and registered dependencies inherited by the crate.
# A missing integration component cannot be hidden by an existing checkout.
sed 's/^members = .*/members = ["crates\/qlm-lexical"]/' Cargo.toml >"$root/Cargo.toml"
cp Cargo.lock "$root/"
cd "$root"
# Cargo drops unreachable lock entries. All remaining releases must be cached.
cargo tree --offline -p qlm-lexical --all-features --edges all --prefix none >dependencies.txt
if grep -E '^(qlm-|pyo3|python|workbench)' dependencies.txt | grep -vE '^qlm-lexical '; then
  echo 'Found a dependency outside the lexical boundary' >&2
  exit 1
fi
cargo test -p qlm-lexical --offline --locked
cargo bench -p qlm-lexical --offline --locked --no-run
for example in vocabulary tokenisation withdrawal capabilities; do
  cargo run --offline --locked --release -p qlm-lexical --example "$example"
done
