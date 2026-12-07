# cand-kn4mix against cand-dv3-ro100k-engine (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 20.873 | 29.714 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.056 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.200 | 0.240 |
| LAMBADA | 0.020 | 0.040 |
| tokens_per_second | 806.089 | 798.363 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 0.523 ± 0.214 | 1.150 ± 0.437 | 0.096 / 0.115 |
| pinned_lambada_openai | 1.546 ± 0.121 | 2.042 ± 0.152 | · / · |
| qlm_clutrr | -0.187 ± 0.059 | -0.326 ± 0.109 | 0.155 / 0.460 |
| qlm_prontoqa | 0.011 ± 0.044 | 0.010 ± 0.057 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.010 | 0.013 | -0.003 ± 0.001 |
| pinned_arc_easy | 2376 | 0.260 | 0.261 | -0.002 ± 0.005 |
| qlm_babi_where_1 | 1000 | 0.198 | 0.347 | -0.149 ± 0.019 |
| qlm_babi_where_2 | 1000 | 0.197 | 0.293 | -0.096 ± 0.019 |
| qlm_babi_where_3 | 1000 | 0.222 | 0.201 | 0.021 ± 0.013 |
