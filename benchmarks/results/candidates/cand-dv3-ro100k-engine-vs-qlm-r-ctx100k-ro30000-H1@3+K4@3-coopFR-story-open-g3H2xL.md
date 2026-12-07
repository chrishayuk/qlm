# cand-dv3-ro100k-engine against qlm-r-ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 29.714 | 35.451 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.037 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.240 | 0.200 |
| LAMBADA | 0.040 | 0.020 |
| tokens_per_second | 798.363 | 634.946 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 1.150 ± 0.437 | 0.923 ± 0.383 | 0.115 / 0.192 |
| pinned_lambada_openai | 2.042 ± 0.152 | 1.901 ± 0.124 | · / · |
| qlm_clutrr | -0.326 ± 0.109 | -0.291 ± 0.100 | 0.460 / 0.695 |
| qlm_prontoqa | 0.010 ± 0.057 | -0.007 ± 0.031 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.013 | 0.004 | 0.008 ± 0.001 |
| pinned_arc_easy | 2376 | 0.261 | 0.258 | 0.003 ± 0.004 |
| qlm_babi_where_1 | 1000 | 0.347 | 0.345 | 0.002 ± 0.013 |
| qlm_babi_where_2 | 1000 | 0.293 | 0.274 | 0.019 ± 0.011 |
| qlm_babi_where_3 | 1000 | 0.201 | 0.193 | 0.008 ± 0.008 |
