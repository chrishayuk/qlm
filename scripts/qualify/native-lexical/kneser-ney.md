# Kneser-Ney spans and the story so far (lexical-native-v7)

Measured on 2 January 2027 against `9057712e` (v6), on the machine named in the ladder's `machine.txt`, with other work running on it. Times are single observations.

## What changed

v6 blends the span half as a chain: each screened span moves the estimate of the shorter ones by its counts, with a pseudo-count of 2 for each distinct event. v7 replaces that chain with two stated mechanisms and keeps the word half, the 0.5 blend and the 1e-8 floor.

* **Interpolated modified Kneser-Ney over every permitted span.** The longest context the prefix and rule allow uses its counts. Every shorter one uses its continuation counts: for each event, the number of distinct bytes that preceded the context when that event followed. A context seen in many different surroundings is a better guess for a new one than a context seen often in one. Each count loses a discount of 0.9, 1.5 or 2.0 for counts of one, two, and three or more, and the escape gets what the discounts freed. This is Chen and Goodman's estimator. The continuation counts are new stated evidence, `left_y` beside `next_y` on each `SpanEvidence` and on the `Marginal`, and `verify` replays them.
* **The story so far.** Each context of at least two bytes seen earlier in the prefix is a draw around the span estimate, with prior weight (1 + the span's total)^0.5 and discount 0.5. A context the training text knows well resists what the story repeats, and a rare one, such as a name, follows it. This is what 256 bytes of attention give a transformer and what a 16-byte span cannot see.

**The screen no longer decides the joint prediction.** Kneser-Ney needs every context of the chain. A chain with gaps has no continuation counts for the missing lengths. The screen, its gains and `Evidence.contributes` are still measured, stated and replayed, and they still decide the utility and longest proposers and the controls. Withdrawal still removes a span from the joint prediction. This is a change of what the screen authorises, and it needs a decision.

## Data

Training: the first 10,000 TinyStories training stories as the native-lexical 10,000-story benchmark holds them, 8,692,527 bytes, SHA-256 `c7b31478…52220a` of the escaped one-story-per-line file. Unseen: 300 stories from the 100,000-story benchmark that are not among them, 239,553 bytes, SHA-256 `3aa9adae…d45879`.

Every parameter was chosen on a development split: a fit on the first 9,000 training stories, scored on the next 500 distinct ones (479,907 bytes). The unseen stories were scored once, for v6 and v7 together, after the rule was fixed.

## Results

Bits per UTF-8 byte, with one stop per story in the numerator. The transformer's unit divides by bytes and stops, and is given as bits per symbol.

| Arm, development split | Bits per byte |
|---|---:|
| v6 | 1.2020 |
| v6 word half with the Kneser-Ney span half, no story layer | 1.1985 |
| v7: and the story layer | **1.1871** |
| v7 span half alone | 1.2161 |
| v6 span half alone | 1.3169 |

| Unseen, fitted on all 10,000 | Bits per byte | Bits per symbol | Pack | Fit peak |
|---|---:|---:|---:|---:|
| v6 | 1.2431 | 1.2415 | 1.7 GB | 5.8 GB |
| v7 | **1.2240** | **1.2225** | 1.8 GB | 6.2 GB |

The gain is 1.2% on the development split and 1.5% on the unseen stories. The pack grows by the continuation counts, about 6%.

**Against byte-level transformers trained on the same 10,000 stories** and scored on the same 300 unseen stories with the same stop: a medium model of 0.82 M parameters (width 128, 4 layers, 256 bytes of context) scores 1.2305 bits per symbol, 0.84 MB at 8 bits. v7 scores 1.2225, below it. A large model (width 256, 6 layers) scores 1.0665, 4.84 MB at 8 bits and 1.0946 at 4 bits, 2.45 MB. v7 is 15% above it. Both transformers were trained outside this repository on a wall-clock budget, with no early stopping, and neither had converged: the large model went from 1.3426 at 755 steps to 1.0665 at 3,270. So they bound a compute-limited model from two sides, and are not the best a transformer can do on these stories. QLM also knows which next bytes are valid UTF-8 and the transformers do not. Only 1,094 of the 239,553 unseen bytes are not ASCII, so this is worth well under 0.01 bits per byte. The graph holds the observations, every count and their evidence, so its storage is not comparable with a model's weights.

## What was tried and not kept

Measured on the development split, with the same counts:

* Discounts estimated from counts of counts at each length, as Chen and Goodman do, scored 1.2966 for the span half alone against 1.2697 with the supplied 0.9, 1.5 and 2.0. The recorded spans have at least four fit occurrences, so their counts of counts describe frequent contexts only.
* Continuation counts derived from the recorded spans alone, without new evidence, cost 0.09 bits per byte in a prototype: most preceding bytes make contexts seen fewer than four times.
* Recording spans seen twice in the fit (`minimum_train` 2) scored 1.1681 in a prototype blend with span weight 0.7, and three times 1.1769, against 1.1844 for four in the same blend. Twice needs a 3.4 GB pack and 11 GB to fit, against 1.6 GB and 5 GB. It is not the standard.
* A Bayesian mixture of the two halves within each story, with fixed share, did not beat the fixed blend.

The discounts and the four story parameters were chosen by hand on the development split and are supplied rule parameters, like the smoothing and the floor. The development figures of v7 and of later definitions are therefore mildly optimistic. The unseen figures are not affected. The discounts and story parameters are declared on the predictor node and bounded on open.

## Synthetic ladder

[The v7 ladder](../../../crates/qlm-lexical/evidence/v7/ladder.json) was recorded at 100, 1,000 and 10,000 stories. Its full arm scores 1.7904, 1.9353 and 2.0999 bits per byte against 1.7994, 1.9720 and 2.2329 under v6, with the same coverage and hits. At 10,000 stories the shuffled control, which lets a random set of spans the size of the screened set vote, scores 2.0679, below the full arm. On this repetitive vocabulary, every span voting is not the best subset.

Not measured: 100,000 stories, open time under load, the ladder at 100,000, smaller machines and other systems.
