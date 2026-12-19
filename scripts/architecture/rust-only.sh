#!/bin/sh
# Run with a Rust toolchain and build tools. No Python setup or Python tests.
set -eu
if [ "${QLM_REQUIRE_NO_PYTHON:-0}" = 1 ]; then
    for name in python python3 pypy pypy3; do
        if command -v "$name" >/dev/null; then
            echo "Unexpected interpreter: $name" >&2
            exit 1
        fi
    done
fi
tree=$(cargo tree --locked --workspace --exclude qlm-python --all-features --edges normal,build --prefix none)
if printf '%s\n' "$tree" | grep -E '^(qlm-python|pyo3(-[^ ]+)?|numpy|cpython|python[0-9]*-sys[^ ]*|rustpython[^ ]*) '; then
    echo "Python dependency in the Rust engine" >&2
    exit 1
fi
cargo build --locked --workspace --exclude qlm-python --lib --bins
result=$(cargo test --locked -p qlm-synth --test acquire acquires_repeated_addition -- --exact --color never)
printf '%s\n' "$result"
printf '%s\n' "$result" | grep -Fx 'test acquires_repeated_addition ... ok' >/dev/null
cargo test --locked -p qlm-block --lib fit::embed
cargo test --locked -p qlm-block --lib fit::relevance
cargo test --locked -p qlm-block --test native_write --test exact_mix --test checkpoint_capabilities
cargo test --locked -p qlm-cli --test run --test composed
