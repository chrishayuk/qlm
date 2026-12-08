#!/bin/sh
# Evaluate one frozen candidate checkpoint for the overnight run and compare it with the baseline:
# smoke-r2 suite, context-use (n=200), full LAMBADA/ARC-Easy and bAbI-where (tasks 1-3). Aggregates only in the comparison.
#   scripts/evaluate_candidate.sh KEY CHECKPOINT_DIR [BASELINE_KEY]
#   LOADER=file.py:fn scripts/evaluate_candidate.sh KEY STATE_FILE [BASELINE_KEY]     # research-code backend
set -e
cd "$(dirname "$0")/.."
KEY=$1; CK=$2; BASE=${3:-qlm-r-ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL}
ART=${QLM_BENCH_ARTIFACTS:-$HOME/chris-source/qlm-bench-artifacts}; mkdir -p "$ART/logs/candidates"
if [ -n "$LOADER" ]; then M="--model backend --loader $LOADER"; else M="--model qlm"; fi
# PY: another interpreter, e.g. a venv holding a local engine build; set QLM_BENCH_ENGINE_BUILD to label it.
# Research-code identity: for a spec X.json the runner records the sibling X.FROZEN.sha256 (its sha256, a re-hash of
# every file it lists, and the research repository's HEAD). Override with QLM_BENCH_CANDIDATE_MANIFEST=path and
# QLM_BENCH_CANDIDATE_GIT=<tag or commit> (e.g. cand-cr1-em). Run a candidate from its tag's checkout, not a moved tree.

run() { OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 nice -n 10 perl -e 'alarm 5400; exec @ARGV' "${PY:-.venv/bin/python}" "$@"; }
run -m qlm_bench.run $M --checkpoint "$CK" --key "$KEY" --split smoke --extra > "$ART/logs/candidates/$KEY-smoke.log" 2>&1
run -m qlm_bench.context $M --checkpoint "$CK" --key "$KEY" --n 200 > "$ART/logs/candidates/$KEY-context.log" 2>&1
run -m qlm_bench.run $M --checkpoint "$CK" --key "$KEY" --split full --tasks pinned_lambada_openai,pinned_arc_easy,qlm_babi_where_1,qlm_babi_where_2,qlm_babi_where_3 \
  > "$ART/logs/candidates/$KEY-full.log" 2>&1
# the baseline's full LAMBADA/ARC-Easy, if not yet run (registry checkpoint reference from the key)
if [ ! -f "results/full/$BASE/pinned_lambada_openai.json" ]; then
  BCK=$(.venv/bin/python -c "import json,sys; print(next(m['checkpoint'] for m in json.load(open('registry/models.json'))['models'] if m['key']==sys.argv[1]))" "$BASE")
  run -m qlm_bench.run --model qlm --checkpoint "$BCK" --key "$BASE" --split full --tasks pinned_lambada_openai,pinned_arc_easy \
    > "$ART/logs/candidates/$BASE-full.log" 2>&1
fi
.venv/bin/python -m qlm_bench.compare "$KEY" "$BASE"
