# cand-kn5ll-ent against cand-dv3-ro100k-engine (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 20.103 | 29.714 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.056 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.220 | 0.240 |
| LAMBADA | 0.020 | 0.040 |
| tokens_per_second | 818.503 | 798.363 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 0.674 ± 0.257 | 1.150 ± 0.437 | 0.154 / 0.115 |
| pinned_lambada_openai | 1.687 ± 0.134 | 2.042 ± 0.152 | · / · |
| qlm_clutrr | -0.212 ± 0.068 | -0.326 ± 0.109 | 0.185 / 0.460 |
| qlm_prontoqa | 0.007 ± 0.031 | 0.010 ± 0.057 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.009 | 0.013 | -0.003 ± 0.001 |
| pinned_arc_easy | 2376 | 0.261 | 0.261 | 0.000 ± 0.003 |
| qlm_babi_where_1 | 1000 | 0.370 | 0.347 | 0.023 ± 0.009 |
| qlm_babi_where_2 | 1000 | 0.288 | 0.293 | -0.005 ± 0.011 |
| qlm_babi_where_3 | 1000 | 0.192 | 0.201 | -0.009 ± 0.010 |
