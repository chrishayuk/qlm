#!/bin/sh
# BENCH-001 baseline freeze (overnight 2026-12-07): full test splits on the published checkpoints and the
# story-memory chain, one process at a time, niced and bounded. TinyStories and MBPP are excluded here.
cd "$(dirname "$0")/.."
T=pinned_lambada_openai,pinned_arc_easy,qlm_prontoqa,qlm_clutrr,pinned_babi,qlm_svamp,pinned_gsm8k,pinned_arithmetic
P=ctx100k-ro30000-H1@3+K4@3-coopFR
for k in "qlm-fr fr" "qlm-bc bc" "qlm-r-$P-story research:$P-story" "qlm-r-$P-story-open research:$P-story-open" \
         "qlm-r-$P-story-open-g3C research:$P-story-open-g3C" "qlm-r-$P-story-open-g3H2xL research:$P-story-open-g3H2xL" \
         "qlm-r-$P-story-open-g3H2xLR research:$P-story-open-g3H2xLR"; do
  set -- $k
  OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 nice -n 10 perl -e 'alarm 7200; exec @ARGV' \
    .venv/bin/python -m qlm_bench.run --model qlm --checkpoint "$2" --key "$1" --split full --extra --tasks $T \
    > "${QLM_BENCH_ARTIFACTS:-$HOME/chris-source/qlm-bench-artifacts}/logs/full-$1.log" 2>&1
  echo "$1: exit $?"
done
