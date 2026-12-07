# benchmarks: independent measurement of QLM (BENCH-001)

The benchmark track measures QLM and reference models on public benchmarks with the EleutherAI
lm-evaluation-harness. It does not change models or train against failures, and it records every result,
including zeros, unsupported evaluations and regressions. Plan and first results:
[docs/benchmarks/BENCH-001.md](../docs/benchmarks/BENCH-001.md). Scorecards: `results/SCORECARD-*.md`.

## Rules

- **Engine independence:** QLM is used only through the public `qlm` package (`qlm.load`, `BlockModel.story_session`),
  pinned in `requirements.lock` (`qlm-engine` from PyPI), never engine internals.
- **Model independence:** one adapter interface (`qlm_bench/backend.py`) serves QLM and, in the tests, a reference model.
  Reference models run through the harness's own Hugging Face backend.
- **Training isolation:** no benchmark item, prompt, answer or item-level result may reach pre-training or mid-training.
  Item-level samples live outside git (`$QLM_BENCH_ARTIFACTS`, default `~/chris-source/qlm-bench-artifacts`). See
  [ISOLATION.md](ISOLATION.md).
- **Checkpoint independence:** any frozen checkpoint directory can be evaluated without changing code (`--checkpoint DIR`).
- **Reproducibility:** results record the checkpoint id, engine revision, library versions, dataset revisions, the
  task configuration, the selection (smoke subset), the samples' sha256, throughput and peak memory.
- **Native and assisted results are separate:** every record says `tools`. All current results are native.

## Layout

| path | what |
|---|---|
| `qlm_bench/backend.py` | QLM as a harness backend: tokenisation, sentence boundaries (END), incremental session |
| `qlm_bench/lm.py` | `BackendLM`, the harness model (`--model qlm`); greedy generation; out-of-vocabulary policy |
| `qlm_bench/run.py` | run a suite split on one model; write `results/<split>/<key>/<task>.json` |
| `qlm_bench/registry.py` | `registry/models.json`: every model, its lineage from checkpoint manifests, and why any cannot be run |
| `qlm_bench/scorecard.py` | `results/SCORECARD-<split>.md` and `results/<split>/summary.json` |
| `suites/v0.1.json` | QLM Benchmark Suite v0.1 (eight benchmarks plus ARC-Easy) |
| `tasks/` | custom harness tasks (TinyStories, CLUTRR, PrOntoQA, SVAMP), datasets pinned to a commit |
| `registry/targets.json` | the research targets (ambitions, not results) |
| `predictions/` | predictions registered before results |
| `scripts/run_registry.py` | run a split on every registry model, bounded and niced |
| `tests/` | adapter contract tests; parity of the adapter with the harness's `HFLM` |

## Use

```
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.lock
.venv/bin/python -c "import qlm; qlm.pull('bc'); qlm.pull('fr')"      # published checkpoints, once
.venv/bin/python -m pytest tests                                       # adapter contract (fast)
QLM_BENCH_REFERENCE=1 .venv/bin/python -m pytest tests                 # + parity with HFLM on GPT-2 (slow, downloads)
.venv/bin/python -m qlm_bench.run --model qlm --checkpoint fr --key qlm-fr --split smoke --extra
.venv/bin/python -m qlm_bench.registry && .venv/bin/python scripts/run_registry.py --split smoke --only qlm- --extra
.venv/bin/python -m qlm_bench.scorecard --split smoke
```

MBPP runs model-generated code. It is recorded as `not-run` unless `--allow-code-execution` is given, and the user
has not yet chosen how to sandbox it.

## Local engine builds

A candidate that needs an unreleased engine is evaluated in its own venv, never the main one:

    PY=$QLM_BENCH_ARTIFACTS/venvs/<build>/bin/python QLM_BENCH_ENGINE_BUILD=<branch@commit> scripts/evaluate_candidate.sh KEY CK

- Every QLM record carries `engine_binary_sha256` and `engine_build`. A local build may report the published version
  string and an `ENGINE_REVISION` naming another commit, so only the binary hash identifies it.
- Before use, a build must reproduce the published engine's log-probabilities on existing checkpoints.
- Recorded builds:
  - `engine/story-read-context-keys@2fd590d` (contextual keys, BND-008). The wheel's sha256 is `5d775952…a3fb` and it
    is kept in `$QLM_BENCH_ARTIFACTS/wheels/2fd590d/`. It reports `0.2.2` and `3fecaa7…-dirty`.
  - 2026-12-07 check: identical to the published 0.2.2 (maximum difference 0.0 over 5,458 tokens on 30 TinyStories
    validation stories) on FR and G3H2xLR.
