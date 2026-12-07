# Training isolation and contamination ledger

Benchmark data must not reach any QLM training or selection workflow. This ledger records every known exposure of a
benchmark's test items to the training tracks, including exposures that did not involve training.

## Rules for this track

- Item-level samples (prompts, generations, per-item scores) stay outside git in `$QLM_BENCH_ARTIFACTS`. Only aggregates
  are committed.
- Do not share item-level failures with the pre-training or mid-training sessions. Aggregates and failure categories are
  allowed (for example "100% answer-format failure", "16% of answers expressible").
- Private confirmation sets come from fresh authors, are kept in `~/chris-source/midcorpus-vault`, and are scored once.
  This track has not created any yet.

## Checks

2026-12-07: distinctive strings from the first test item of each benchmark were searched for in
`~/chris-source/training-corpus` (excluding sealed sets, which were not read), `esoteric/q-lm/data` and
`esoteric/q-lm-mid/mid`.

| benchmark | found | where | use |
|---|---|---|---|
| GSM8K test | yes (as a file) | `esoteric/q-lm/data/mid/public/gsm8k_test.jsonl` | MID-GROUND-001 `mid/public_coverage.py`: **vocabulary coverage counts only** (which words and numbers the base can express). Nothing trained, tuned or solved, and no answers read. |
| SVAMP | yes (as a file) | `esoteric/q-lm/data/mid/public/svamp.json` | same coverage count |
| ASDiv | yes (as a file) | `esoteric/q-lm/data/mid/public/asdiv.xml` | same coverage count |
| PrOntoQA, CLUTRR, bAbI | no | | |
| TinyStories validation | no item search | | QLM pre-trains on the TinyStories training split; the benchmark uses the separate validation split |

**Assessment:** the GSM8K, SVAMP and ASDiv test sets have been seen by the mid track at the level of word counts.
The words they were found to lack (for example *per*, *altogether*, *initially*) are recorded in
`docs/mid/ground-001-v1.md`. A later choice of vocabulary or grounding wording made with that list in view would be
design exposure. If such a choice is made, record it here and treat results on these three sets as exposed.

## Design exposure recorded during the overnight run (2026-12-07)

- **~03:00, BND-008 and later "S" candidates.** The pre-training session fits learned binding keys on TinyStories plus
  2,000 generated binding stories from its own templates. Names, objects, places and verbs are disjoint from its
  probe, and no bAbI location words are used. No bAbI item or text is used.
  - The stories are structurally bAbI-like ("X walked to the Y").
  - The choice to add them came after the bAbI-where aggregates had been shared with that session.
- **Label:** bAbI-where results for any candidate trained on these stories are **near-domain transfer**, not
  independent evidence. Each such candidate is scored once, frozen. Independence rests on the session's held-out
  probe, TinyStories dev bits, LAMBADA, ARC-Easy and CLUTRR, none of which resemble the templates.
- **Flagged by:** the pre-training session itself, before any result existed.
- **~02:25, bAbI passage statistics.** BENCH-001 shared two aggregates with the pre-training session. On task 1, the
  needed sentence is within the last 3 sentences in 86.6% of items. On task 2, the median passage is 14 sentences, and
  both needed sentences are within the last 3 in about 20% of items. A later change to the story read's window is
  therefore design-exposed for bAbI task 2. That session's rule: such a change must be justified on TinyStories alone,
  and its bAbI task 2 results are marked exposed.
- **Candidates actually scored overnight:**
  - dv3-engine and dv3-engine-nocache were designed on 2026-12-06, before both exposures.
  - dv3-ro100k-engine only refits dv3's readout on more TinyStories sentences.
  - None of the three was trained on the generated binding stories, and none changes the read's window, so their bAbI
    results are not exposed.

## BIND-T sealed transfer set (frozen 2026-12-07 ~08:50, before any development in the architectural investigation)

From 08:40 on 2026-12-07 one agent runs both pre-training development and evaluation; the user asked it to take over
the pre-training work. BENCH is therefore no longer independent of the developer, and these controls replace that
independence:
- BIND-T was written and frozen before any mechanism was examined, and its hashes are recorded here.
  - Generator `916a77fbd278aca1a605476f92c85b2c18a718d5695c7e20fb02c2aae6ecfa86`.
  - Items `a2fe7444d5f066ad52f4f00599d44dc2485ec06fba5e3ae447bca8dc36fff250`: 4,200 items, 2,100 twin pairs.
  - Both are kept in `$QLM_BENCH_ARTIFACTS/sealed/bind-t/`, outside git. The scorer is `qlm_bench/bindt.py`.
- Entity pools are split in half (`pools.json`). BIND-T uses the sealed half. Development probes must use the dev
  half and **other templates**.
- Development is judged on dev probes and TinyStories dev only. BIND-T is scored once per frozen candidate, and never
  used to choose between variants of a candidate.
- If BIND-T is ever used for a choice, that use is recorded here and BIND-T is spent.
- **BIND-T use log, 2026-12-07.** Scored once each, never used to choose:
  - **Baselines:** FR, FR-story, G3H2xL, dv3-engine, dv3-ro100k-engine, GPT-2, SmolLM2-135M and Qwen3-0.6B-Base.
  - **ARCH arms:** `eboost-h1-g1-nocache` (chosen in round 1), `eboost-h1-g0-nocache` (ablation),
    `eboost-h2-g4-nocache` (capability arm, labelled) and `ekv-h1-g1-zs` (chosen in round 4).
  - Each choice was fixed on dev data and committed in q-lm branch `arch/2026-12-07-binding` before its scoring.
  - The rounds after round 1 were prompted by *public-benchmark* regressions (LAMBADA, bAbI-where) and dev
    decompositions, not by BIND-T.
  - **Caveat:** the bAbI-where regression of the round-1 candidate shaped round 2 (keeping the cache, adding recency).
    bAbI-where results for later ARCH arms are therefore partly design-exposed.
  - **Status:** BIND-T stays sealed for item content. It has had 4 ARCH scorings.
