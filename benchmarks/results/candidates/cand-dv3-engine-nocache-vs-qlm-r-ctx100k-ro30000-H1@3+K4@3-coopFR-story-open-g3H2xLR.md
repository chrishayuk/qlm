# cand-dv3-engine-nocache against qlm-r-ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 37.523 | 34.990 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.074 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.200 | 0.200 |
| LAMBADA | 0.000 | 0.000 |
| tokens_per_second | 264.650 | 747.226 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 0.450 ± 0.281 | 0.954 ± 0.403 | 0.077 / 0.096 |
| pinned_lambada_openai | 0.336 ± 0.105 | 1.916 ± 0.125 | · / · |
| qlm_clutrr | -0.110 ± 0.037 | -0.282 ± 0.100 | 0.030 / 0.570 |
| qlm_prontoqa | -0.001 ± 0.029 | -0.006 ± 0.033 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.002 | 0.004 | -0.002 ± 0.001 |
| pinned_arc_easy | 2376 | 0.258 | 0.257 | 0.001 ± 0.003 |
| qlm_babi_where_1 | 1000 | 0.183 | 0.322 | -0.139 ± 0.013 |
| qlm_babi_where_2 | 1000 | 0.146 | 0.258 | -0.112 ± 0.012 |
| qlm_babi_where_3 | 1000 | 0.133 | 0.192 | -0.059 ± 0.012 |
