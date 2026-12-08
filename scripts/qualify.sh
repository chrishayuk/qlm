#!/usr/bin/env bash
# Qualify a revision of the engine: every check, one record each, a machine-readable summary.
#
#   scripts/qualify.sh [--only rust,python,parity,checkpoint,perf] [--skip GROUP,...] [--out DIR] [--waive perf:ID=REASON]
#   make qualify
#
# Checks (scripts/qualify/run.py documents each): cargo fmt, clippy (all targets, -D warnings), the workspace tests;
# the Python extension built into .venv and every python/tests suite (the Makefile's parity targets as their own
# commands, the rest directly; a suite whose data is missing is skipped with the missing paths); native nr7-em parity
# against the frozen reference; checkpoint hashes, tamper refusal, round trip and composed-checkpoint refusal;
# performance and peak RSS against the base ref (default origin/main, built in a fresh temporary worktree the run
# creates and removes; an existing directory is never used unless QUALIFY_REUSE_BASE=1, and never removed);
# determinism within and across processes.
#
# Writes qualify/summary.json and qualify/logs/ (ignored by git) and prints a markdown table. `qualified` is true only
# when every required stage ran and passed and every perf flag is waived; "partial" when a required stage's group was
# excluded with --only/--skip; exit 1 when it is false. Bounded: the whole run is killed after QUALIFY_TIMEOUT seconds (default 14400).
#
# Environment: QLM_RESEARCH, QLM_ARCH, QLM_BENCH, QUALIFY_REF_CKPT, QUALIFY_NR7_CKPT, QUALIFY_BASE_REF,
# QUALIFY_BASE_DIR, QUALIFY_REUSE_BASE, QUALIFY_KEEP_BASE, QUALIFY_TOKENS, QUALIFY_ROUNDS, QUALIFY_MAX_LOAD, QUALIFY_LOAD_WAIT (see run.py). PYTHON_BASE: the interpreter the
# venv is created from when .venv is missing (default python3; it then needs maturin, numpy, scipy, scikit-learn and pytest installed).
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_DATASETS_OFFLINE=1 QLM_OFFLINE=1
if [ ! -x .venv/bin/python ]; then
    echo "creating .venv from ${PYTHON_BASE:-python3}"
    "${PYTHON_BASE:-python3}" -m venv .venv
    .venv/bin/pip install -q maturin numpy scipy scikit-learn pytest
fi
exec perl -e 'alarm shift; exec @ARGV' "${QUALIFY_TIMEOUT:-14400}" .venv/bin/python scripts/qualify/run.py "$@"
