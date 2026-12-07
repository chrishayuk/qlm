# cand-ov-st-s5k against cand-dv3-ro100k-engine (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 19.812 | 29.714 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.250 | 0.000 |
| CLUTRR | 0.074 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.180 | 0.240 |
| LAMBADA | 0.100 | 0.040 |
| tokens_per_second | 610.139 | 798.363 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 2.977 ± 0.624 | 1.150 ± 0.437 | 0.114 / 0.115 |
| pinned_lambada_openai | 8.455 ± 0.701 | 2.042 ± 0.152 | · / · |
| qlm_clutrr | -0.297 ± 0.115 | -0.326 ± 0.109 | 0.645 / 0.460 |
| qlm_prontoqa | 0.007 ± 0.053 | 0.010 ± 0.057 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.045 | 0.013 | 0.032 ± 0.003 |
| pinned_arc_easy | 2376 | 0.267 | 0.261 | 0.005 ± 0.008 |
| qlm_babi_where_1 | 1000 | 0.797 | 0.347 | 0.450 ± 0.020 |
| qlm_babi_where_2 | 1000 | 0.699 | 0.293 | 0.406 ± 0.020 |
| qlm_babi_where_3 | 1000 | 0.398 | 0.201 | 0.197 ± 0.019 |
