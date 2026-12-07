# cand-dv3-ro100k-engine against qlm-r-ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 29.714 | 34.990 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.037 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.240 | 0.200 |
| LAMBADA | 0.040 | 0.000 |
| tokens_per_second | 798.363 | 747.226 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 1.150 ± 0.437 | 0.954 ± 0.403 | 0.115 / 0.096 |
| pinned_lambada_openai | 2.042 ± 0.152 | 1.916 ± 0.125 | · / · |
| qlm_clutrr | -0.326 ± 0.109 | -0.282 ± 0.100 | 0.460 / 0.570 |
| qlm_prontoqa | 0.010 ± 0.057 | -0.006 ± 0.033 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.013 | 0.004 | 0.009 ± 0.001 |
| pinned_arc_easy | 2376 | 0.261 | 0.257 | 0.005 ± 0.004 |
| qlm_babi_where_1 | 1000 | 0.347 | 0.322 | 0.025 ± 0.013 |
| qlm_babi_where_2 | 1000 | 0.293 | 0.258 | 0.035 ± 0.012 |
| qlm_babi_where_3 | 1000 | 0.201 | 0.192 | 0.009 ± 0.011 |
