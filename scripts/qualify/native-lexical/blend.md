# A measured blend of the two halves (lexical-native-v8)

Measured on 2 January 2027 on this branch, with the data and splits of [the v7 measurements](kneser-ney.md), on the machine named in the ladder's `machine.txt`, with other work running on it. Times are single observations.

## What changed

v7 gives the span half a fixed weight of 0.5 against the word half. How much each half should count depends on how sure each one is. After `Tim saw a big` the word half knows many endings and the span half few; inside a long name the span half is nearly certain. v8 measures that dependence by deleted interpolation (Jelinek and Mercer, 1980):

1. A model is counted on the fit stories alone, under the same rule with its own 4/5 boundary, in memory.
2. It predicts every check story. Each event falls in one of 16 × 16 cells, by the largest probability of the word half and of the span half.
3. EM runs 60 times on the span weight of each cell with at least 30 events, starting from `span_weight`. Each step sets a cell's weight to the mean share the span half takes of the blended probability of its events.

The `Blend` node states each cell's events, and the weight of each cell with enough of them. `verify` measures them again and compares, and open refuses a weight outside 0 to 1, a weight for a cell without enough events, or a cell with enough events and no weight. Every other cell keeps the supplied `span_weight`. The levels, minimum and iterations are rule parameters on the predictor node.

The weights are measured on a model of 4/5 of the stories and used on the model of all of them, as deleted interpolation always is. The check stories are scored in up to eight threads and joined in story order, so the weights do not depend on the threads.

## Calibration split

The blend's weights were fitted on a calibration split inside the 9,000 development training stories. A fit on the first 8,000 was scored on 500 stories after them (561,069 bytes). The options in the tables below were compared on both splits, and the development figures were in view when one was kept, so not every choice was made on the calibration split alone. v7's discounts and story parameters were chosen by hand on the development split. The development figures are therefore mildly optimistic. The unseen stories were not used for any choice, and their figures are not affected.

| Blend, fitted on the calibration split | Calibration | Development |
|---|---:|---:|
| Fixed 0.5 (v7) | 1.1944 | 1.1875 |
| Fixed 0.6 | 1.1927 | 1.1853 |
| 8 × 8 cells | 1.1595 | 1.1535 |
| **16 × 16 cells (v8)** | **1.1572** | **1.1513** |
| 24 × 24 cells | 1.1561 | 1.1506 |
| 16 × 16 cells and whether the two halves agree on their best byte | 1.1563 | 1.1507 |
| 16 × 16 cells and four lengths of the longest earlier repeat in the story | 1.1542 | 1.1490 |
| 8 × 8 cells and seven repeat lengths, with the repeat's next byte as a third part | 1.1561 | 1.1508 |

These were computed offline from the per-event probabilities of each half. The 16 × 16 row equals QLM's own v8 score, 1.1513, to four places. Finer cells and the repeats gain 0.002 or less, not enough for the complexity. A repeat model as a separate part, with its success rate counted on the calibration split, did not help: the story layer already follows repeats up to 16 bytes.

On the calibration split the supplied discounts and story parameters are at a flat optimum. Discounts of 0.7, 1.2 and 1.8, or 0.95, 1.7 and 2.4, scored 1.1994 and 1.2070 against 1.1942 with the fixed blend. Story weights 0.5 or 2, powers 0.4 or 0.6, discounts 0.3 or 0.7, and a shortest context of three bytes scored between 1.1937 and 1.1974. Only three bytes was better, by 0.0005. A shortest context of one byte cost 0.013.

## Development split

| Fit on 9,000 stories | Bits per byte | Fit | Fit peak | Pack |
|---|---:|---:|---:|---:|
| v7 | 1.1871 | 14 s | 5.5 GB | 1,773,763,240 bytes |
| v8 | **1.1513** | 20 s | 5.4 GB | 1,773,772,272 bytes |

The blend costs 9 KB of pack and about 6 s of fit at this size, for the second count and the scoring of the check stories.

## What the predictor reads, and a working subset

The pack holds every story, every recorded span with its counts, continuation counts and screen measurements, every word context and the blend, as ordinary Core declarations with named properties. It is the full evidence, so that every answer can be verified and edited, and it is not comparable with a network's weights.

The v8 development model states 2,312,622 spans, with 5,941,530 count cells and 5,940,928 continuation cells, and 1,685,572 word contexts with 2,760,946 count cells. With a byte, a parent index and a cell count for each span and context, and an event and a count for each cell, fixed-width fields would take about 116 MB. Variable-length counts would take about half of that. These figures are arithmetic on the counts, not a measured format.

Keeping only spans seen more often is the subset the rule already offers, `minimum_train`. Measured on the development split under v8:

| `minimum_train` | Spans | Bits per byte | Pack | Fit peak |
|---:|---:|---:|---:|---:|
| 2 | not counted | 1.1424 | 3.83 GB | 11.8 GB |
| 3 | not counted | 1.1471 | 2.35 GB | 7.1 GB |
| **4 (standard)** | 2,312,622 | **1.1513** | 1.77 GB | 5.4 GB |
| 8 | 1,041,914 | 1.1632 | 1.04 GB | not measured |
| 16 | 497,151 | 1.1773 | 0.72 GB | not measured |
| 32 | 239,611 | 1.1909 | 0.56 GB | not measured |

At 32, one span in ten of the standard rule, the score is within 0.004 of v7 at the standard rule, with a third of its pack. The word contexts and their cells are the same at every row, and the pack keeps every story.

## Unseen stories

The 300 unseen stories of [the v7 measurements](kneser-ney.md) were scored a second time after every choice above was made and committed, and no choice followed. The first look scored v6 and v7 together. This look scored v8, fitted on all 10,000 training stories, together with the log-linear blend that is now proposed separately.

| Fit on 10,000 stories | Bits per byte | Bits per symbol | Fit | Fit peak | Pack |
|---|---:|---:|---:|---:|---:|
| v6 | 1.2431 | 1.2415 | 14 s | 5.8 GB | 1,841,144,648 bytes |
| v7 | 1.2240 | 1.2225 | 16 s | 6.2 GB | 1,956,465,632 bytes |
| v8 | **1.1934** | **1.1919** | 21 s | 6.2 GB | 1,956,474,688 bytes |

The byte-level transformers trained on the same 10,000 stories, scored in bits per symbol: the medium model of 0.82 M parameters 1.2305, and the large model 1.0665 in 32-bit floats and 1.0946 at 4 bits (2.45 MB). v8 beats the 0.82 M-parameter model by 0.039 and is 9% above the large model at 4 bits and 12% above it in 32-bit floats: it sits between the two. Both transformers were trained outside this repository on a wall-clock budget, with no early stopping, and neither had converged: the large model went from 1.3426 at 755 steps to 1.0665 at 3,270. So they bound a compute-limited model from two sides, and are not the best a transformer can do on these stories. QLM also knows which next bytes are valid UTF-8 and the transformers do not. Only 1,094 of the 239,553 unseen bytes are not ASCII, so this is worth well under 0.01 bits per byte.

To reproduce the v8 row, with the two files of the v7 measurements:

```bash
cargo run --release --locked -p qlm-lexical --example heldout -- \
    stories.txt 10000 unseen.txt 300 "$(mktemp -d)/fit"
```

It prints the SHA-256 of both files, `c7b31478…52220a` and `3aa9adae…d45879` here, the pin, 239,553 bytes, 1,094 of them not ASCII, and 1.1934 bits per byte and 1.1919 per symbol. The row was reproduced this way twice more after the second look, with the same figures.

The Workbench check of the `history-3` source trial (`In the garden the little`, 100 lesson stories) reads `girl` at 0.7563, and 0.6205 with the source withdrawn. Under v6 its bounds were above 0.76 and below 0.64, and they are now above 0.74 and below 0.64.

Not measured: 100,000 stories, the ladder at 100,000, other machines and systems, and the blend on other text.

## Also tried

Interpolated absolute discounting of the word contexts, with discounts 0.3, 0.7 and 1.0 chosen on the calibration split, made the word half worse alone (1.3297 against 1.3010 on the development split). Inside v8's blend it gained 0.002, and it was not kept.
