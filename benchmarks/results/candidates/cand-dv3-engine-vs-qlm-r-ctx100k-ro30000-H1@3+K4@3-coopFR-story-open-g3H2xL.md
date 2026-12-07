# cand-dv3-engine against qlm-r-ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 33.503 | 35.451 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.037 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.200 | 0.200 |
| LAMBADA | 0.060 | 0.020 |
| tokens_per_second | 117.939 | 634.946 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 1.121 ± 0.439 | 0.923 ± 0.383 | 0.115 / 0.192 |
| pinned_lambada_openai | 1.952 ± 0.155 | 1.901 ± 0.124 | · / · |
| qlm_clutrr | -0.298 ± 0.104 | -0.291 ± 0.100 | 0.485 / 0.695 |
| qlm_prontoqa | -0.001 ± 0.060 | -0.007 ± 0.031 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.011 | 0.004 | 0.006 ± 0.001 |
| pinned_arc_easy | 2376 | 0.256 | 0.258 | -0.002 ± 0.003 |
| qlm_babi_where_1 | 1000 | 0.293 | 0.345 | -0.052 ± 0.010 |
| qlm_babi_where_2 | 1000 | 0.242 | 0.274 | -0.032 ± 0.010 |
| qlm_babi_where_3 | 1000 | 0.175 | 0.193 | -0.018 ± 0.008 |
