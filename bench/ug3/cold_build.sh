#!/bin/sh
set -eu
d=$(mktemp -d "${TMPDIR:-/private/tmp}/ug3cold.XXXXXXXX")
printf '%s\n' "$d"
cp -R Cargo.toml Cargo.lock .cargo src dependencies vendor corpus "$d/"
(
  cd "$d"
  export CARGO_TARGET_DIR="$d/target"
  export CARGO_HOME="$d/cargo-home"
  cargo fmt --check
  cargo clippy --offline --locked -j 1 --all-targets -- -D warnings
  cargo test --offline --locked -j 1
  cargo build --offline --locked -j 1 --release
)
printf '%s\n' "$d/target/release/ug"
