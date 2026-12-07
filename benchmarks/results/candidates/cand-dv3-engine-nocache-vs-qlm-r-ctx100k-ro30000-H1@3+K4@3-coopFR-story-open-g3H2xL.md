# cand-dv3-engine-nocache against qlm-r-ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 37.523 | 35.451 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.074 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.200 | 0.200 |
| LAMBADA | 0.000 | 0.020 |
| tokens_per_second | 264.650 | 634.946 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 0.450 ± 0.281 | 0.923 ± 0.383 | 0.077 / 0.192 |
| pinned_lambada_openai | 0.336 ± 0.105 | 1.901 ± 0.124 | · / · |
| qlm_clutrr | -0.110 ± 0.037 | -0.291 ± 0.100 | 0.030 / 0.695 |
| qlm_prontoqa | -0.001 ± 0.029 | -0.007 ± 0.031 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.002 | 0.004 | -0.002 ± 0.001 |
| pinned_arc_easy | 2376 | 0.258 | 0.258 | -0.001 ± 0.003 |
