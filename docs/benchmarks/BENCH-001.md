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

[`benchmarks/predictions/2026-12-07-gsm8k-user.md`](../../benchmarks/predictions/2026-12-07-gsm8k-user.md),
recorded before any QLM result: 7% on full GSM8K for the current mid-trained model.

## First results (2026-12-07)

Scorecards: `benchmarks/results/SCORECARD-smoke.md` (round 2: pinned datasets) and `SCORECARD-smoke-r1.md` (round 1,
kept as recorded). Lineage: `benchmarks/results/LINEAGE.md`. Frozen overnight baseline:
`benchmarks/results/BASELINE-2026-12-07.md`. Smoke subsets are small (about 50 items), so a few points is noise.

### 1. The vocabulary is a hard ceiling

QLM's 8,525-word vocabulary holds 12 numbers, so a large share of gold answers cannot be written at all:

| benchmark | answers QLM can write |
|---|---|
| arithmetic | 8% |
| SVAMP | 28% |
| GSM8K | 16% |
| ARC-Easy | 36% |
| LAMBADA | 58% |
| bAbI | 98% |
| CLUTRR | 72% (including *nephew* and *niece*, out of vocabulary) |

On GSM8K and SVAMP, every QLM checkpoint fails answer extraction on 100% of items.

### 2. Sentence-level checkpoints cannot see earlier sentences

Context use (`qlm_bench/context.py`, n=200) measures the gain in log-probability of the gold answer from the real
passage compared with another item's passage. It has two swaps: `all` replaces the whole context; `earlier` keeps
the last sentence and replaces the sentences before it.

- Every checkpoint without story memory has an earlier-sentence gain of exactly 0.000 nats. The block restarts at each
  sentence boundary, so the passage of a benchmark prompt is invisible at `Answer:`.
- Reading the whole prompt as one sentence (`boundaries=none`) does not help: attention barely reads distant words
  (≈0.00 ± 0.01).
- All of the cross-sentence context use in the lineage arrives with the story cache (FR → FR-story):

| step | TinyStories ppl (smoke) | LAMBADA earlier gain | ARC-E earlier gain | CLUTRR decisions changed (gold gain) |
|---|---|---|---|---|
| FR | 62.6 | 0.003 | 0.000 | 0% (0.00) |
| FR-story | 41.9 | 1.902 | 0.861 | 51% (−0.29) |
| + opening prior | 41.7 | 1.902 | 0.861 | 51% (−0.29) |
| + g3C | 40.0 | 1.886 | 0.877 | 56% (−0.30) |
| + g3H2xL (baseline A) | 35.5 | 1.901 | 0.923 | 70% (−0.29) |
| + g3H2xLR (baseline B) | 35.0 | 1.916 | 0.954 | 57% (−0.28) |

- The later steps lower perplexity by 6.9 and leave context use flat.
- On CLUTRR the cache changes most decisions but lowers the gold answer's probability: it copies relation words from
  the story. This is lexical reuse, not composition.
- No step moves an accuracy above chance: LAMBADA 0–2%, ARC-E about 20%, PrOntoQA 54% (chance), CLUTRR about 4%,
  bAbI 0.
- Across all 62 checkpoints, Spearman ρ between perplexity and LAMBADA earlier gain is −0.49. The relation is
  bimodal (cache or no cache), not graded.

Context use of the reference models (n=200, earlier-sentence gain in nats ± se; QLM's best is baseline B):

| model | LAMBADA | ARC-Easy | CLUTRR gain (decisions changed) | PrOntoQA |
|---|---|---|---|---|
| QLM G3H2xLR | 1.92 ± 0.12 | 0.95 | −0.28 (57%) | ≈0 |
| GPT-2 124M | 6.35 ± 0.31 | 6.08 ± 0.40 | +0.25 (47%) | 0.01 |
| SmolLM2-135M | 6.94 ± 0.31 | 10.56 ± 0.50 | +0.18 (77%) | 0.01 |
| Qwen3-0.6B-Base | 7.37 ± 0.34 | 9.60 ± 0.47 | −0.37 (61%) | 0.02 |
| Qwen3-0.6B | 7.83 ± 0.39 | 10.59 ± 0.51 | −0.22 (54%) | −0.01 |

- QLM's cross-sentence context use is about a quarter of GPT-2's on LAMBADA, and about a sixth on ARC-Easy.
- The gain is the log-probability of the same gold string, so it is comparable across tokenisers. QLM is scored only
  on items whose gold answer its vocabulary can write.
- PrOntoQA gains nothing from context even for Qwen3-0.6B, and CLUTRR's gain is negative for Qwen too. At this size
  class those two tasks do not separate models on context use.

### 3. Why bAbI is 0%

The first word of each generation, on 60 items whose gold answers are 98% expressible:

| model | off-task word, not in the passage | wrong word from the passage | gold among the first words | distinct outputs |
|---|---|---|---|---|
| FR | 59 | 0 | 0 | 1 ("his mom.") |
| G3H2xL | 54 | 5 | 0 | 10 |
| GPT-2 | 17 | 31 | 11 | 42 |

QLM mostly does not produce an answer-shaped continuation at all. To remove that confound, `qlm_babi_where_{1,2,3}`
poses bAbI's "where" questions as a forced choice among the six locations. The lexical controls on the same items:

| task | needs | last location in a sentence naming the subject | last location in the passage | most frequent location |
|---|---|---|---|---|
| 1 | retrieval with state updates | 100% | 52.7% | 48.9% |
| 2 | one composition step (object carried by a person) | 0% | 39.9% | 38.5% |
| 3 | "where was X before Y" | — | 14.0% | 24.9% |

Results on the full 1,000 items per task (accuracy % ± standard error; chance 16.7):

| model | task 1 (retrieval) | task 2 (one composition step) | task 3 ("before") |
|---|---|---|---|
| FR | 15.4 ± 1.1 | 16.0 ± 1.2 | 16.7 ± 1.2 |
| FR-story | 35.7 ± 1.5 | 27.0 ± 1.4 | 19.3 ± 1.2 |
| G3H2xL (baseline A) | 34.5 ± 1.5 | 27.4 ± 1.4 | 19.3 ± 1.2 |
| G3H2xLR (baseline B) | 32.2 ± 1.5 | 25.8 ± 1.4 | 19.2 ± 1.2 |
| dv3-engine (candidate) | 29.3 ± 1.4 | 24.2 ± 1.4 | 17.5 ± 1.2 |
| dv3-engine-nocache (candidate) | 18.3 ± 1.2 | 14.6 ± 1.1 | 13.3 ± 1.1 |
| GPT-2 124M | 23.9 ± 1.3 | 21.6 ± 1.3 | 9.5 ± 0.9 |
| SmolLM2-135M | 22.0 ± 1.3 | 22.7 ± 1.3 | 12.8 ± 1.1 |
| Qwen3-0.6B-Base | 51.3 ± 1.6 | 31.3 ± 1.5 | 4.9 ± 0.7 |
| *control: recency* | *52.7* | *39.9* | *14.0* |

- The story cache gives QLM a clear lead over GPT-2 and SmolLM2 on this format.
- No model beats the recency control on any task, Qwen3-0.6B included. The cache behaves like a recency and frequency
  prior over passage words, not like binding.
- Task 2 is the composition test: beating 39.9% requires binding the object to its carrier and the carrier to a
  location.
- Paired with baseline A over the same items, dv3 is lower on every task: task 1 −5.2 ± 1.0 points, task 2
  −3.2 ± 1.0, task 3 −1.8 ± 0.8. That is a regression in retrieval. Without the cache, the dv3 read is near chance.
- dv3's real parent is G3H2xLR (baseline B), so the read's own effect is dv3 minus G3H2xLR, paired: task 1
  −2.9 ± 0.8, task 2 −1.6 ± 0.8, task 3 −1.7 ± 0.6, LAMBADA +0.7pp ± 0.1, ARC-E 0.0 ± 0.3. The other part of the drop
  against baseline A comes from the H2xL → H2xLR step (task 1: 34.5 → 32.2).
- The pre-training session's probe gives a mechanism: the dv3 read prefers words from two sentences back over the
  last sentence. That anti-recency prior is the opposite of what bAbI's structure rewards.

### 4. Reference models (smoke, round 2)

| model | TinyStories ppl | arithmetic | bAbI | CLUTRR | PrOntoQA | SVAMP | GSM8K | ARC-E | LAMBADA |
|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | 17.9 | 0% | 0% | 13% | 54% | 0% | 2% | 32% | 40% |
| SmolLM2-135M | 9.2 | 2% | 0% | 4% | 44% | 2% | 0% | 52% | 36% |
| Qwen3-0.6B-Base | 8.1 | 92% | 10% | see scorecard | | | 48% (round 1) | 66% (round 1) | |

Qwen3-0.6B-Base's 48% on the GSM8K smoke subset is in line with its published GSM8K results, a sanity check of the
pipeline.

### 5. Overnight candidates from the pre-training track (2026-12-07)

Each candidate was compared with baseline A (G3H2xL) on the same protocol (`scripts/evaluate_candidate.sh`). Full
LAMBADA (5,153 items) and ARC-Easy (2,376) are compared item by item, so each difference has a standard error.

| candidate | smoke TS ppl | LAMBADA earlier gain | full LAMBADA acc (paired difference) | full ARC-E (paired difference) |
|---|---|---|---|---|
| G3H2xL (baseline A) | 35.5 | 1.901 ± 0.124 | 0.45% | 25.8% |
| dv3-engine (g3H2xLR + BND-005 distance-aware read + INT, cache on) | 33.5 | 1.952 ± 0.155 | 1.07% (+0.62pp ± 0.14) | 25.6% (−0.2 ± 0.3) |
| dv3-engine-nocache | 37.5 | 0.336 ± 0.105 | 0.2% (−0.2pp ± 0.1) | 25.8% (−0.1 ± 0.3) |
| **dv3-ro100k-engine** (dv3, readout refitted on ~100k sentences) | **29.7** | 2.042 ± 0.152 | **1.3% (+0.8pp ± 0.1)** | 26.1% (+0.3 ± 0.4) |

- **Throughput:** measured back to back with the same texts (`qlm_bench/speed.py`), dv3 shows no regression: scoring
  133 tok/s against 134, generation 171 against 127, at load 17–26. An earlier report of a fivefold slowdown came from
  comparing runs made under different load, and was withdrawn.

Pre-training results reported to this track but not sent as candidates (their own synthetic probes, not benchmark
data):
- **BND-006** (learned contextual keys): binding stays at chance. Frozen-state probes decode the owner and the
  queried name at 100%, so the information is in the states, but the addressing does not use it.
- **BND-007** (mention links): with hand-set weights, synthetic binding reaches 74–78%. The fitted version is the
  next candidate.
- **Prediction recorded before any bAbI run** (pre-training session, 2026-12-07 ~02:30): binding lifts bAbI-where
  tasks 1 and 2, not task 3.

How much of bAbI a 3-sentence read can see:
- Task 1: the supporting fact is within the last 3 sentences in 86.6% of items.
- Task 2: both supporting facts are within the last 3 sentences in about 20% of items. A read limited to 3 sentences
  is capped there.

- **BND-007, fitted:** the link weight stays at 0 on TinyStories, and hand-set links worsen dev bits. Nearly every
  story sentence mentions the protagonist, so the links select too much. Negative.
- **BND-008** (contextual keys fitted on TinyStories plus generated binding stories; see `benchmarks/ISOLATION.md`):
  - It binds in distribution (S2, 11 names: location 0.73, two-hop 0.68, against 0.50).
  - It does **not** transfer to held-out names and phrasings (0.50 on every probe task).
  - With 100 names, the keys learn nothing at rank 16 (S4) or at rank 64 (S5).
  - Reported here as binding taught in distribution, not a capability.
  - The engine path exists: contextual keys are ported (`engine/story-read-context-keys@2fd590d`, parity 2.7e-14
    against the numpy reference).

- **Fixed prefix-similarity addressing** binds held-out names (location 0.61, one hop 0.74) but costs 0.13 to 2 bits
  on TinyStories. Negative as a pre-training change.
- **Blind reading of generated stories** (pre-training track; 55 fresh prompts, 165 stories, two readers, 78% exact
  agreement):
  - coherent horizon: G3H2xL 0.88, G3H2xLR 0.86, dv3 1.67 (paired +0.79 ± 0.27; better 36, worse 13);
  - character breaks 29 → 7, loops 15 → 40.
  - Not measured by this track, which has no generation-quality benchmark.
  - dv3 reads better as stories while retrieving bAbI locations slightly worse.

**dv3-ro100k-engine**, the night's scorecard candidate, scored once at 04:30:
- **Identity:** spec sha256 `ddca9149…2dde`; it runs on the released qlm 0.2.2.
- **What changed:** only dv3's readout was refitted, on about 100k TinyStories training sentences instead of 30k.
- **Paired differences, on the full splits:**

| against | LAMBADA | ARC-E | bAbI-where 1 | bAbI-where 2 | bAbI-where 3 |
|---|---|---|---|---|---|
| G3H2xL (baseline A) | +0.8 ± 0.1 | +0.3 ± 0.4 | +0.2 ± 1.3 | +1.9 ± 1.1 | +0.8 ± 0.8 |
| G3H2xLR (baseline B, dv3's parent) | +0.9 ± 0.1 | +0.5 ± 0.4 | +2.5 ± 1.3 | +3.5 ± 1.2 | +0.9 ± 1.1 |
| dv3-engine | +0.2 ± 0.1 | +0.5 ± 0.3 | +5.4 ± 1.4 | +5.1 ± 1.3 | +2.6 ± 1.0 |

- **Smoke perplexity** falls from 35.5 to 29.7. The pre-training track reports TinyStories dev bits falling from 3.950
  to 3.725, with the fit stopped by its budget before converging.
- **Context use** moves up but within noise: LAMBADA 2.04 ± 0.15 against 1.90, ARC-E 1.15 ± 0.44 against 0.92.
- **Retrieval:** the larger readout fit removes dv3's bAbI-where regression and is now level with or above both
  baselines.
- **Throughput:** no regression. Back to back it scores 1,023 tok/s against 892 for G3H2xL and 963 for dv3, and
  generates 1,004 against 886.
- **What does not change:**
  - Every accuracy is still near the floor: LAMBADA 1.3%, ARC-E 26%.
  - bAbI-where stays below the recency control (34.7% against 52.7% on task 1; 29.3% against 39.9% on task 2).
  - Cross-sentence context use is still about a third of GPT-2's.
  - The pre-training track's probe gives binding and hops at 0.50.
- **Reading:** this is the strongest QLM checkpoint so far on every measure this track takes. The gain comes from
  scale in the readout, not a new capability.

**dv3-ro100k-c-engine**, scored once at 05:31:
- **Identity:** spec sha256 `2d742ad6…d7bc`.
- **What changed:** dv3-ro100k's readout fit was continued for 95 more iterations. Dev bits went from 3.7253 to
  3.7170, and the fit was still stopped by its budget.
- **Paired against dv3-ro100k, on the full splits:**
  - LAMBADA 0.0 ± 0.0;
  - ARC-E −0.3 ± 0.2;
  - bAbI-where −1.2 ± 0.9, −2.5 ± 0.9, −1.1 ± 0.9.
- **Smoke perplexity** 29.6 against 29.7. Context use is unchanged.
- **Reading:**
  - Nothing improves on the public measures.
  - The bAbI task 2 drop is about 2.8 standard errors, out of 5 comparisons. It is suggestive but not established.
  - If it holds, more readout fitting buys TinyStories bits at a small cost in using the passage.
  - The handover keeps dv3-ro100k as its "after" checkpoint. That was agreed before this result, so no checkpoint is
    chosen on test scores.

## Architectural investigation (2026-12-07, 08:30–11:30)

The user asked this track to take over pre-training for a three-hour investigation, so one agent ran both development
and evaluation. Its safeguards are in `benchmarks/ISOLATION.md`. The full report is in q-lm branch
`arch/2026-12-07-binding`, `docs/results/arch-2026-12-07.md`.

**BIND-T** is a sealed transfer set: 4,200 items of entity binding and one-step composition in TinyStories vocabulary.
Each item has a twin that asks about the other entity, so a model that ignores who is asked scores exactly 50%.
Accuracy (%):

| model | COPY | LOC | UPD | CARRY | ATTR | ORDER |
|---|---|---|---|---|---|---|
| FR (no story memory) | 50.0 | 49.9 | 49.8 | 49.7 | 49.5 | 50.0 |
| G3H2xL | 86.0 | 48.8 | 50.5 | 49.4 | 51.3 | 49.8 |
| dv3-ro100k-engine | 92.8 | 49.3 | 49.7 | 50.7 | 49.5 | 50.0 |
| **ekv-h1-g1-zs** (ARCH candidate) | 94.3 | **59.7** | **58.7** | 50.7 | **73.2** | **60.2** |
| ARCH capability arm (two reads, γ = 4; over the TinyStories budget) | 98.0 | 76.6 | 80.2 | 73.7 | 91.0 | 73.8 |
| GPT-2 124M | 99.7 | 50.8 | 53.2 | 49.3 | 51.2 | 50.0 |
| SmolLM2-135M | 98.3 | 52.4 | 54.7 | 49.4 | 52.7 | 54.7 |
| Qwen3-0.6B-Base | 99.7 | 81.2 | 76.3 | 58.1 | 88.2 | 62.7 |

**How a transformer binds** (`benchmarks/tools/binding_trace.py`, an external comparator that never feeds QLM):
- Qwen3-0.6B, which binds, reads the right place at the answer position from layers 17–22 (+0.33 attention mass on the
  gold place over the foil, layer 19, head 5).
- Before that, from layers 12–16, each place token attends to its own sentence's name (+0.50). Part of this "write"
  signal is recency, because the own name is nearer.
- GPT-2, which does not bind, has no such read (+0.01 at most).

ARCH candidate `ekv-h1-g1-zs`, scored once and paired against dv3-ro100k:
- LAMBADA 0.0 ± 0.0; ARC-E 0.0 ± 0.1.
- bAbI-where −1.0 ± 0.4 / −0.2 ± 0.1 / −5.9 ± 0.7.
- Smoke TinyStories perplexity 29.9 against 29.7. Context use unchanged.
- In blind reading (58 fresh prompts, two readers) the coherent horizon is lower: −0.42 ± 0.23.
- It is not adopted. It is a demonstrated mechanism (binding transfers to sealed BIND-T at no TinyStories cost), not a
  better model.

## Second ARCH window (2026-12-07, 10:45–13:45): benchmark movement
One agent developed and evaluated; exposure is in `benchmarks/ISOLATION.md`. Each arm below was frozen on dev data and
scored once.

Paired against dv3-ro100k-engine on full splits; smoke TinyStories; fresh confirmation set BIND-C:

| arm | TS smoke perplexity | LAMBADA | ARC-E | bAbI-where 1 / 2 / 3 | BIND-C LOC / UPD / ATTR / ORDER | throughput |
|---|---|---|---|---|---|---|
| dv3-ro100k-engine | 29.7 | 1.3% | 26.1% | 34.7 / 29.3 / 20.1 | 49.0 / 49.8 / 50.4 / 48.1 | 798 |
| kn4mix (linear; not adopted) | 20.9 | −0.3 | −0.2 | **−14.9 / −9.6** / +2.1 | · | 806 |
| kn4ll-ent | 20.7 | −0.3 ± 0.1 | 0.0 | **+2.3 ± 0.9** / −0.5 / −0.9 | 49.8 / 49.8 / 49.4 / 49.6 | 720 |
| **kn5ll-ent (candidate)** | **20.1** | −0.3 ± 0.1 | 0.0 ± 0.3 | **+2.3 ± 0.9** / −0.5 / −0.9 | 49.8 / 49.8 / 49.6 / 49.6 | 819 |
| stack3 (labelled capability arm) | 20.1 | −0.3 ± 0.1 | 0.0 | +0.4 / −1.0 / **−3.1 ± 1.1** | **58.8 / 57.5 / 65.6 / 62.5** | · |

**kn5ll-ent** is dv3-ro100k with an exact-context Kneser-Ney 5-gram memory over its *own* training text, mixed
log-linearly at w 0.3, plus an entity-consistency term.

**Generation** (blind reading, two readers, fresh prompts):

| prompts | horizon, base → candidate | change |
|---|---|---|
| 320–415 (39 prompts) | 1.71 → 2.67 | +0.96 ± 0.26 |
| 224–319 (64 prompts) | 2.09 → 2.59 | +0.50 ± 0.30 |
| pooled | | **+0.67 ± 0.21 sentences** |

**Not moved:**
- standard bAbI (generation exact match): 0, for a structural reason. QLM ends every answer with "." before END.
- GSM8K / SVAMP: 0.
- PrOntoQA: 54%.

The full ARCH report is in q-lm branch `arch/2026-12-07-binding`, `docs/results/arch-2026-12-07.md`.

### Update 12:28: final candidate of the second window
**stack5-h2g2:** kn5ll-ent plus a sharpness-gated, two-read, entity-addressed copy re-weighting. For generation it
adds a soft no-repeat term.

| arm | TS smoke | LAMBADA | ARC-E | bAbI-where 1 / 2 / 3 | BIND-C LOC / UPD / CARRY / ATTR / ORDER | tok/s |
|---|---|---|---|---|---|---|
| dv3-ro100k-engine | 29.7 | 1.3% | 26.1% | 34.7 / 29.3 / 20.1 | 49.0 / 49.8 / 52.1 / 50.4 / 48.1 | 798 |
| kn5ll-ent (fallback) | 20.1 | −0.3 ± 0.1 | 0.0 | +2.3 ± 0.9 / −0.5 / −0.9 | 49.8 / 49.8 / 51.0 / 49.6 / 49.6 | 819 |
| stack5 (one read, gated) | 20.1 | −0.3 ± 0.1 | 0.0 | +2.3 ± 0.9 / −0.5 / −0.9 | 57.5 / 55.8 / 51.2 / 64.4 / 61.5 | 676 |
| **stack5-h2g2 (final)** | 20.2 | −0.3 ± 0.1 | 0.0 | **+2.3 ± 0.9** / −0.5 / −0.9 | **61.7 / 63.7 / 58.8 / 67.9 / 63.3** | 736 |

**Generation, final reading** (all arms together, 112 prompts, two readers):

| comparison | horizon | well-formed | progress |
|---|---|---|---|
| final − base | +0.53 ± 0.20 | +0.09 ± 0.02 | +0.63 ± 0.13 |
| kn5ll-ent − base | +0.60 ± 0.22 | · | · |
| final − kn5ll-ent | −0.11 ± 0.22 | · | · |

**Not moved:**
- **LAMBADA:** 42% of targets are `<unk>`. The count memory drains the copy class: that is the −0.3.
- **Standard bAbI:** the model writes dialogue after "Answer:".
- **ARC:** knowledge.
- **GSM8K / SVAMP / PrOntoQA / CLUTRR:** no change beyond smoke noise.

**Full splits, 12:45 (measurement only).** Both are at chance for both models; the smoke CLUTRR difference was noise.

| task | base | final |
|---|---|---|
| CLUTRR (n 1048) | 5.8% | 5.2% |
| PrOntoQA (n 500) | 51.6% | 51.6% |

**Option, 12:58: stack5-h2g3** (the same stack with a sharper read, γ 3). It was scored once.
- **BIND-C:** COPY 95.0, LOC 68.3, UPD 70.4, CARRY 62.3, ATTR 74.8, ORDER 71.7.
- **BENCH:** paired results identical to stack5-h2g2.
- **TinyStories smoke:** 20.6.
- **Throughput:** 760 tok/s.
- **Cost:** in generation it costs −0.63 ± 0.25 horizon (dev). It is therefore an option for the scoring setting only,
  with γ 2 kept for generation; the choice is the user's.

## ARCH window 13:47–15:47: cand-ov-st-mix4 (contextual state + open vocabulary)
The candidate was frozen at 14:15 and scored once. It is one configuration for scoring and generation.

**Mechanisms:**
- **Entity state:** entity slots with overwrite and recency updates.
- **Learned read:** a state-read gate and slot selection learned from pre-training counts.
- **QA component:** a small question-and-answer component of pre-training, independently constructed from QLM's own
  training stories, with bAbI's names, rooms and frame held out.
- **Open vocabulary:** spelling, plus context-keyed copying of out-of-vocabulary words.

| | dv3-ro100k (base) | stack5-h2g2 | **ov-st-mix4** |
|---|---|---|---|
| TinyStories smoke perplexity (open vocabulary for the candidate) | 29.7 | 20.2 | **19.6** |
| LAMBADA full (paired against base) | 1.3 | −0.3 ± 0.1 | **4.5 (+3.3 ± 0.3)** |
| ARC-Easy full | 26.1 | 0.0 | 26.7 (+0.6 ± 0.8) |
| bAbI-where 1/2/3 full (forced choice) | 34.7 / 29.3 / 20.1 | +2.3 / −0.5 / −0.9 | **79.7 / 69.9 / 39.8 (+45 / +41 / +20)** |
| **standard bAbI, generative, 500 test items (25 per task)** | **0.0** | 0 (smoke) | **19.4 ± 1.8** |
| standard bAbI smoke (60) | 0 | 0 | 26.7 |
| CLUTRR / PrOntoQA smoke | 3.7 / 54 | 5.6 / 54 | 7.4 / 54 |
| GSM8K smoke | 0 | 0 | 0 |
| BIND-C COPY / LOC / UPD / CARRY / ATTR / ORDER | | 93 / 62 / 64 / 59 / 68 / 63 | **97 / 84 / 86 / 89 / 89 / 74** |
| scoring throughput (tokens/s, smoke) | 798 | 736 | 786 |

**Standard bAbI per task:**

| task | 1 | 4 | 8 | 2 | 12 | 3 | 11 | 5, 13 | 20 | 6, 7, 9, 10, 14–19 |
|---|---|---|---|---|---|---|---|---|---|---|
| exact match | 76 | 68 | 52 | 48 | 36 | 32 | 24 | 20 | 12 | 0 |

**GSM8K smoke (100):**
- Expressible answers: 24% closed vocabulary, 100% open.
- Gold answer appears in the question: 8%.
- Outputs containing a number: 0, for every model.
- Base and stack generate `<unk>` runs; the candidate spells fallback symbols.

**Generation (blind reading of the fresh pool devprompts-v2, rows 0–63, two readers):**
- Horizon 1.53 against 2.84 for the previous generation setting (−1.32 ± 0.29).
- The state read regresses free generation.

**Protocol notes:**
- Adapter correction 71a1c49 (the separating space in generation).
- The open-vocabulary crash on words longer than 24 characters was fixed before the full LAMBADA run; it changes no
  scored item.

**Second frozen candidate, cand-ov-st-s5k** (state over the full stack5-h2g2, original memory):
- TinyStories smoke 19.8; LAMBADA full 4.5 (+3.2 ± 0.3); bAbI-where as ov-st-mix4.
- Standard bAbI (500): 17.8.
- BIND-C 98 / 87 / 89 / 91 / 91 / 78.
- Throughput 610 tokens/s.
- Generation (fresh rows 128–191): horizon −0.97 ± 0.31 against the previous generation setting.
- ov-st-mix4 remains the candidate.

**Third frozen candidate, cand-ov-st-mix4em** (ov-st-mix4 with the state-read weight fitted by maximum likelihood):
- TinyStories smoke 19.6; LAMBADA full 4.5 (+3.2 ± 0.3); bAbI-where 79.7 / 69.9 / 39.7; ARC-Easy 26.8.
- Standard bAbI (500): 18.0; fresh QA 19.6.
- BIND-C 94 / 73 / 74 / 81 / 88 / 66; throughput 729 tokens/s.
- Free generation in the engine's generation setting matches the previous best on fresh prompts: horizon +0.04 ± 0.31.
- This is the recommended candidate.

**Computational state (2026-12-07, 15:28–17:28).** Candidates add an operation read and a Boolean read to
cand-ov-st-mix4em. In both, the model learns when to use the read and which operation and operands; execution and
comparison are supplied primitives.
- cand-nr3-em: GSM8K 1.36%, SVAMP 18.7%, arithmetic 70.4%; everything else identical to ov-st-mix4em.
- cand-nr6-em: standard bAbI (500) 34.0; GSM8K 1.14%; SVAMP 16.0%; arithmetic 70.4%; language-modelling and retrieval
  results identical (LAMBADA 4.5, bAbI-where 79.7/69.9/39.7, ARC-Easy 26.7).
- cand-nr7-em: nr6-em with the question-frame fix; arithmetic 90.2%, GSM8K 1.29%, SVAMP 17.3%. It is not blind to
  nr6-em's arithmetic test result (see ISOLATION.md).
- Recommended: cand-nr7-em.

## Consolidation checkpoint (2026-12-07 evening): nr7-em evaluated completely, fresh confirmation

nr7-em was evaluated on every benchmark directly (nothing inherited from nr6-em), from its frozen revision (all
FROZEN.sha256 entries verified first; `v6/numop.py` had been edited after the freeze with an off-by-default experiment
and was restored).

| benchmark | ov-st-mix4em | nr7-em |
|---|---|---|
| Exact arithmetic (full) | 0 | 90.2% |
| Exact arithmetic, **fresh** 2,000 items (`suites/fresh.json`) | · | **90.5%** (nr6-em frozen: 70.9%) |
| GSM8K (full, flexible) | 0 | 1.29% (genuine computations ≈0.3%, see below) |
| SVAMP (full) | 0 | 17.3% |
| standard bAbI (babi25, 500) | 18.0% | 34.0% |
| LAMBADA (full) | 4.5% | 4.5% |
| ARC-Easy (full) | 26.8% | 26.7% |
| bAbI-where 1/2/3 (full) | 79.7 / 69.9 / 39.7 | 79.7 / 69.9 / 39.7 |
| TinyStories ppl (smoke) | 19.645 | 19.677 |
| context-use gains | | identical |
| scoring tok/s (smoke, shared machine) | 729 | 716 |

**GSM8K, corrected decomposition.** The earlier diagnostic counted lm-eval's per-filter sample records, so every item
twice (rates unaffected). Of nr7-em's 17 correct answers, 2 copy a stated quantity, 3 are the gold computation, 1 is the
gold computation re-associated, about 9 are a different derivation that happens to give the gold value, and 2 have
non-binary gold steps: about 4 genuine computations in 1,319. The gold is reachable within two operations over the read's
distinct quantities on 53.8% of items. SVAMP by contrast is genuine: of its 52 correct answers 49 are the gold equation (one-operation items 22.1%, two-operation items 4.8%). Details: q-lm-arch `docs/results/arch-2026-12-07-compute.md` §10.

**Identity.** `nr6-em.json` and `nr7-em.json` are byte-identical (the fix is in code). The harness hashes the spec and
the loader only, so a research candidate's identity must be the hash of its whole FROZEN manifest; native-engine
checkpoints will carry it in their id.

**Memory, corrected.** The computational reads were reported as adding about 8 MB. That was wrong: their counted gate tables (1.76 M keys) take 553 MB as Python dicts, and peak RSS per benchmark process is 1.64–1.75 GB for nr7-em against 1.02–1.09 GB for ov-st-mix4em (+0.65 GB). The engine port (qlm PR #61) holds the same tables in 37.5 MB with identical gate values.

**Harness.** Local data files are now pinned by their sha256 (`qlm_bench/run.py`), so fresh confirmation sets run
under the same revision rule as hub datasets.
