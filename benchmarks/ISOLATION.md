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
