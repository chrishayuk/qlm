# BENCH-001: QLM public benchmark infrastructure and first baseline (2026-12-07)

A separate evaluation track alongside pre-training and mid-training. It measures and does not train. Code and
records: [`benchmarks/`](../../benchmarks/README.md). This document gives the decisions, the validation and the
first results.

## Decisions

| question | decision |
|---|---|
| harness | EleutherAI lm-evaluation-harness 0.4.13, pinned with every other dependency in `benchmarks/requirements.lock` |
| QLM interface | `qlm-engine` 0.2.2 from PyPI, public API only: `qlm.load`, `BlockModel.story_session` (incremental, story memory where the checkpoint has it) |
| suite | QLM Benchmark Suite v0.1, in the user's order: TinyStories, exact arithmetic, bAbI, CLUTRR, PrOntoQA, SVAMP, GSM8K, MBPP; plus ARC-Easy and LAMBADA |
| protocols | standard harness configurations where the harness has the task (GSM8K 5-shot with strict and flexible extraction, arithmetic, bAbI, MBPP 3-shot, ARC-Easy, LAMBADA); custom tasks pinned to a dataset commit for CLUTRR (zero-shot choice among 18 relations, split gen_train234_test2to10), PrOntoQA (Logic-LM's 500, zero-shot true/false), SVAMP (5-shot answer-only, numeric match) and TinyStories (validation stories, rolling log-likelihood) |
| decoding | greedy for every model, as the standard tasks specify; sampling options are refused, not ignored |
| smoke subset | fixed: first 50 test documents (arithmetic 5 per subtask; bAbI the first 3 of each of its 20 tasks; CLUTRR the first 6 of each of its 9 hop counts, because its test file is ordered by hop count) |
| references | GPT-2 124M, SmolLM2-135M, Qwen3-0.6B-Base and Qwen3-0.6B (post-trained, used here as a base model: no chat template, so thinking is off), revisions pinned in the registry, through the harness's own `HFLM` on Apple MPS in float32 |
| native or assisted | everything here is native (`tools: none`). Assisted runs, when they exist, get separate rows |

### How QLM reads benchmark text

- Words come from `qlm.tokenize`, the training tokeniser: lowercase words, numbers and single other characters.
  A sentence boundary (END) is inserted after `.`, `!` or `?` when more text follows, because QLM is trained on
  sentences. END is scored like any other token.
- **Out-of-vocabulary words.** Two artefacts showed up in the first runs, so this is now explicit policy.
  - A conditional continuation that contains a word the model does not have scores −∞: the model cannot produce
    it. Scoring `<unk>` instead credits the model with an easier string. On CLUTRR, byte-length normalisation then
    made the out-of-vocabulary relation *nephew*, the most frequent gold answer, a favourite: acc_norm 46% for a
    model whose plain accuracy was 2%.
  - Rolling log-likelihood (TinyStories) scores `<unk>` (closed-vocabulary perplexity), and the unknown-token share
    is reported with it. QLM lowercases and maps unknown words to `<unk>`, so its word perplexity is computed on
    an easier string than GPT-2's and **is not comparable across model families**. It is comparable between QLM
    checkpoints, which share one 8,525-word vocabulary.
- **Answer expressibility.** Every QLM record carries the share of gold answers that the vocabulary can write at
  all. This is a hard ceiling on the score, and the scorecard prints it as `(≤x%)`. The vocabulary holds only 12
  numbers (1–5, 10, 12, 15, 20, 30, 100, 911), so the ceiling is 8% on the arithmetic tasks and 16% on the GSM8K
  smoke subset.
- No context window: QLM reads the whole prompt. A reference model's prompt is left-truncated as `HFLM` does it
  (GPT-2's 1,024 tokens truncate some GSM8K 5-shot prompts).

## Validation of the adapter

`BackendLM`, the adapter, is written once against a small backend interface. Driving GPT-2 through that interface
must give exactly what the harness's own `HFLM` gives on the same requests
(`QLM_BENCH_REFERENCE=1 pytest tests/test_reference_parity.py`, all pass):

- ARC-Easy, 10 documents × 4 choices: log-likelihoods within 1e-3, greedy flags identical;
- GSM8K 5-shot, 3 documents, 64 generated tokens, including left truncation: identical text;
- rolling log-likelihood of two texts: within 1e-3.

On the QLM side, `tests/test_qlm_adapter.py` checks these:

- scores equal the engine's own `StorySession` to 1e-12;
- the greedy flag;
- the out-of-vocabulary policy;
- deterministic generation, including the `max_gen_toks` limit and stop sequences matched on tokens;
- refusal of sampling options.

## Lineage and the registry

`registry/models.json` is built from the checkpoints' own manifests:

- the 2 published checkpoints (BC, FR);
- 62 research checkpoints in q-lm `ckpt/`, each with its parent (`derived_from`), arm and training size;
- the references;
- rows that cannot be evaluated, each with the reason.

Two of those rows bear on the user's request.

- **Mid-trained capabilities** (`qlm-mid-capabilities`, `qlm-mid-merged`): unsupported. The MidCorpus capabilities
  take structured inputs; a public text benchmark cannot be posed to them.
- **`qlm-mid-ground-g4frozen`**: MID-GROUND-001's frozen learner is the one mid-trained component that reads text.
  It reads a word problem, chooses an expression over add, absdiff, mul, rem and max2, and computes it (G4: 0.52 on
  one operation, 0.40 on two).
  - *Correction:* an earlier draft said it executes on acquired programs. G4's primary result used **native
    (supplied) arithmetic**; execution on acquired programs was a separate, labelled coverage report.
  - The user approved its integration on 2026-12-07 as separate arms: frozen as is, with a lossless number adapter,
    with expanded operations, and oracle grounding. Native and acquired execution are to be reported apart.
  - The integration was deferred because the overnight run of 2026-12-07 was pre-training only.

## Pre-registered prediction

`benchmarks/predictions/2026-12-07-gsm8k-user.md` (in the research repository `chrishayuk/q-lm`),
recorded before any QLM result: 7% on full GSM8K for the current mid-trained model.


## Where the results are

This repository holds the benchmark infrastructure only: the adapter, the task and suite definitions, the registry,
the runner, the scorecard tools and their tests. It measures and never trains.

The following are research records and live in the research repository (`chrishayuk/q-lm`, `benchmarks/`):
- the results;
- the candidate evaluations;
- the isolation ledger;
- the pre-registered prediction;
- the fresh arithmetic confirmation set and its task definitions.

The 2026-12-07 findings are in `docs/benchmarks/BENCH-001-results.md` there. Runs write to `benchmarks/results/`, which is
git-ignored here. The original branch (`bench/bench-001`, dc19ee8, 46 commits) is preserved as a git bundle with SHA-256
in `~/chris-source/qlm-archive/bench-001-2026-12-08/`.
