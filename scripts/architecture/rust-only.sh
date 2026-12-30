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
# Cargo exits successfully for empty filters and ignored tests. Keep the
# full suites and require a specific executed witness in each one.
require_test() {
    witness=$1
    shift
    result=$(cargo test --locked "$@" -- --color never --format pretty) || {
        printf '%s\n' "$result" >&2
        exit 1
    }
    printf '%s\n' "$result"
    if ! printf '%s\n' "$result" | grep -Fx "test $witness ... ok" >/dev/null; then
        echo "Missing or ignored Rust-only test: $witness" >&2
        exit 1
    fi
}
require_test acquires_repeated_addition -p qlm-synth --test acquire acquires_repeated_addition
require_test fit::embed::tests::the_embedding_is_u_root_s_and_deterministic -p qlm-block --lib fit::embed
require_test fit::relevance::tests::running_sums_form_the_reference_system -p qlm-block --lib fit::relevance
require_test fit::corpus::tests::verified_splits_drive_vocabulary_prefix_and_whole_story_limits -p qlm-block --lib fit::corpus
require_test fit::native::tests::every_observation_matches_execution_including_end_reset_edit_and_replay -p qlm-block --lib fit::native
require_test acquired_read_composes_with_live_exact_mix_and_reloads -p qlm-block --test exact_memory_read
require_test exact_context_follows_edges_and_refuses_a_broken_chain -p qlm-block --test exact_mix
require_test a_checkpoint_loaded_session_executes_the_acquired_capability -p qlm-block --test checkpoint_capabilities
require_test it_says_what_answers_and_answers_each_request_alone -p qlm-cli --test run
require_test a_base_checkpoint_runs -p qlm-cli --test composed
require_test cold_acquisition_retains_the_active_veto_and_training_loss -p qlm-cli --test occurrence
