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
- **BIND-C fresh confirmation set** (frozen 2026-12-07 10:55, before any ARCH-009+ experiment).
  - Location: `$QLM_BENCH_ARTIFACTS/sealed/bind-c/`. Hashes: generate.py `93236bb6…3920`, items.jsonl `1ad251c2…c59`
    (3,360 items).
  - Its entity pools, phrasings and one structure (GIVE) are disjoint from BIND-T and from the dev probes.
  - It replaces BIND-T (which has had 4 ARCH scorings) for any new generalisation claim. Each frozen candidate is
    scored on it once.
- **ARCH second window (2026-12-07, 10:45–13:45), exposure log.** One agent developed and evaluated.
  - **Dev sources added:**
    - LAMBADA's own **validation** split (cimec/lambada, `$QLM_BENCH_ARTIFACTS/lambada-dev.jsonl`);
    - bAbI's **validation** split for where-tasks 1–3 (`babi-where-valid.jsonl`).
    Both are disjoint from the scored test splits.
  - **Test-split exposure:**
    - One aggregate fact on the lambada_openai test targets (vocabulary and passage coverage), not used for a choice.
    - The bAbI-where collapse of `cand-kn4mix` prompted the switch to a log-linear mixture. That choice was then made
      on the bAbI validation split and TinyStories dev. bAbI-where results for later ARCH arms are therefore partly
      design-exposed.
  - **Scored once each:** `cand-kn4mix`, `cand-kn4ll-ent`, `cand-kn5ll-ent` (the candidate) and
    `cand-stack3-capability` (labelled capability arm).
  - **BIND-C:** scored for the baseline and those arms, once each, never used to choose.

### 2026-12-07, ARCH second window, after 11:50 (one agent; development and evaluation)
Each was frozen on dev data before being scored once:
- **stack3, a capability arm:** BENCH and BIND-C.
- **stack5:** BENCH, BIND-C, and fresh prompts 416–483 (three-arm blind reading). Its rule was written at 12:02, before
  scoring.
- **stack5-h2g2, two reads:** BIND-C, then BENCH.

No public or BIND-C result was used to change a mechanism or parameter. Generation-weight choices (w 0.2/0.45/0.6) used
dev prompts 128–223 only.
- **12:45, measurement only:** full CLUTRR and PrOntoQA for the frozen final candidate stack5-h2g2 and the base. No
  selection followed.
- **12:55:** stack5-h2g3 (sharper second read, γ 3), frozen on the dev binding probe and bAbI dev, scored once on BIND-C,
  then on BENCH. It is reported as an option; no further selection was made on these results.

### 2026-12-07 14:15 (ARCH window 13:47–15:47)
- Frozen at 14:15: `cand-ov-st-mix4`, the open-vocabulary contextual-state candidate (hashes in q-lm-arch
  `docs/tables/explore/candidates/ov-st-mix4.FROZEN.sha256`).
- It was selected on dev only: LAMBADA dev, bAbI validation (forced and generative), devprobe binding and
  TinyStories dev.
- Then scored once on BENCH (smoke, context use, full LAMBADA/ARC/bAbI-where) and on the fresh sealed BIND-C set.
- **Adapter change before scoring (71a1c49):** generation returns the text it adds to the decoded context. A
  generated word therefore keeps its separating space, which bAbI's literal target " {{answer}}" requires.
  - Earlier QLM bAbI scores were 0 under both versions, because the models wrote dialogue.
  - Every bAbI number from now on uses the corrected adapter.

### 2026-12-07 14:44
- Frozen at 14:44: `cand-ov-st-s5k` (open vocabulary + state over the full stack5-h2g2 with the original memory; hashes in `ov-st-s5k.FROZEN.sha256`). It was selected on dev generation readings and dev QA/bits only. It was scored once on BENCH, BIND-C and the babi25 suite.

### 2026-12-07 15:07
- Frozen at 15:07: `cand-ov-st-mix4em` (ov-st-mix4 with the read weight fitted by EM; hashes in `ov-st-mix4em.FROZEN.sha256`). It was selected on dev bits, QA and generation readings. It was scored once on BENCH, BIND-C and babi25.

### 2026-12-07 16:04 (computational-state window)
- Frozen at 16:04: `cand-nr3-em` (ov-st-mix4em + operation read; hashes in `nr3-em.FROZEN.sha256`). Selected on dev only: the independent numeric corpus dev, GSM8K and SVAMP TRAIN splits, own arithmetic, TinyStories dev bits. No benchmark test item was seen before freezing.
- Frozen at 16:23: `cand-nr6-em` (nr3-em + Boolean read over state + post-answer end + signed values, selector retrained on the corpus with negative bare arithmetic; hashes in `nr6-em.FROZEN.sha256`). Selected on dev only (bAbI VALIDATION split tasks 1,6,9,10; numeric dev sets as for nr3-em). Note: candidate 1 (nr3-em) full results were not read before this freeze.
- Frozen at 16:39: `cand-nr7-em` = nr6-em with one bug fix. The question frame passed to the operation selector now ends at the question's "?", as in the selector's training; before, it ran on to include the answer label. **Disclosure:** the bug was found while diagnosing nr6-em's TEST result on arithmetic subtraction (about 50 percent), so nr7-em is not blind to that test result. The fix was checked on dev only (own arithmetic, GSM8K and SVAMP TRAIN splits) and scored once.

### 2026-12-07 18:14 (consolidation checkpoint)
- Fresh arithmetic confirmation data `data/fresh/arithmetic-s20261207.jsonl` (sha256 f5830407…3e51; `scripts/make_fresh_arithmetic.py 20261207 200`): 2,000 items, 200 per subtask, drawn from the public item distribution with a new seed; items whose context occurs in EleutherAI/arithmetic were redrawn (252). Created to confirm nr7-em's arithmetic result after its disclosed test-informed fix. Never used for selection or fitting; each candidate is scored on it once.
- `v6/numop.py` in q-lm-arch had been edited after the nr6/nr7-em freeze (ARCH-047 depth features, off by default); restored to the frozen revision (q-lm-arch fec6c71) so the FROZEN.sha256 check passes before the complete nr7-em evaluation.
- Fresh arithmetic, scored once per candidate (18:16–18:19): **nr7-em 90.5%** (2,000 items; 100% on all nine single-operation subtasks, 1dc 5.0%) against 90.2% on the public test; **frozen nr6-em 70.9%** (run from q-lm-arch 75b5411, its frozen revision; subtraction 48.5–52%) against 70.4% on test. The frame fix's effect replicates on data it was not informed by. Two runs made by mistake with the post-fix code under the nr6/nr3 spec files (not the frozen candidates) were deleted unread beyond their means.
- Identity finding: `nr6-em.json` and `nr7-em.json` are byte-identical (the fix is in `v6/numread.py`), and the bench manifest hashes the spec and the loader, not the candidate's FROZEN manifest. A candidate's identity must be the hash of its whole FROZEN.sha256 file list (engine consolidation: checkpoint identities).
- GSM8K diagnostic (18:21), nr7-em frozen test outputs: the corrected decomposition (q-lm-arch `tools/gsm_decompose.py`) read the gold solutions' step annotations of the 17 correct items to classify them (computed as gold / other route / copy). Aggregates only; used for reporting, not for selection or fitting. Future candidates are scored on GSM8K test once, as before.
- 2026-12-07: `cand-nr7-em-native` and `cand-nr7-em-native-babi25` are an engine re-scoring of the already-frozen `cand-nr7-em`. They are not a new candidate. The research stack is replaced by the engine's native composition (qlm engine/compose-nr7 4a359a9, PR #64; loader `python/research/arch_backend.py:load`, venv `venvs/compose-nr7-4a359a9`) over the same frozen artifacts, with numop's scorer as the pluggable policy. These runs check parity only: per-item predictions are compared with `cand-nr7-em`'s. Nothing was selected or fitted on them.

### 2026-12-07 20:46–22:46 (sequential-state research window)
- Development on dev splits only: GSM8K and SVAMP TRAIN splits (including oracle fits on disjoint parts of the train splits, labelled as diagnostics, never candidates), the independent numeric corpus dev set, and bAbI VALIDATION.
- **Disclosure (21:23):** the direction "collection state for counting" (ARCH-051) was chosen after reading nr7-em's per-task aggregates on the babi25 TEST run (task 7 = 0/25; tasks 14, 15, 16, 19 = 0/25). No test items were read; development of the mechanism used the VALIDATION split and an authored corpus (no bAbI names, items or places). Any candidate from it is therefore not blind to those per-task aggregates.
- Frozen at 21:57: `cand-cr1-em` = nr7-em + collection read (ARCH-051: per-entity item sets updated by event types learned by EM from an authored corpus; counted gate; post-answer end). Hashes in q-lm-arch `cr1-em.FROZEN.sha256` (commit acd9922). Selected on dev only: bAbI VALIDATION tasks 7, 8, 1, 6, 2 (50 each: task 7 0 → 36/50, others identical to nr7-em) and numeric dev (GSM8K/SVAMP train and own arithmetic identical; own corpus dev 64 → 62). Subject to the 21:23 disclosure. Scored once.
- 22:11 cand-cr1-em scored once (frozen 21:57): babi25 test 500 = 37.4% (nr7-em 34.0; only task 7 changed, 0 → 17/25); GSM8K flexible 1.29% (= nr7-em); SVAMP 17.0% (nr7-em 17.3, one item); pinned and fresh arithmetic 90.2 / 90.5 (= nr7-em). No test items were read; no change after scoring.
