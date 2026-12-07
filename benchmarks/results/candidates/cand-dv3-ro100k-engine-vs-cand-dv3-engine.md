# cand-dv3-ro100k-engine against cand-dv3-engine (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 29.714 | 33.503 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.037 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.240 | 0.200 |
| LAMBADA | 0.040 | 0.060 |
| tokens_per_second | 798.363 | 117.939 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 1.150 ± 0.437 | 1.121 ± 0.439 | 0.115 / 0.115 |
| pinned_lambada_openai | 2.042 ± 0.152 | 1.952 ± 0.155 | · / · |
| qlm_clutrr | -0.326 ± 0.109 | -0.298 ± 0.104 | 0.460 / 0.485 |
| qlm_prontoqa | 0.010 ± 0.057 | -0.001 ± 0.060 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.013 | 0.011 | 0.002 ± 0.001 |
| pinned_arc_easy | 2376 | 0.261 | 0.256 | 0.005 ± 0.003 |
| qlm_babi_where_1 | 1000 | 0.347 | 0.293 | 0.054 ± 0.014 |
| qlm_babi_where_2 | 1000 | 0.293 | 0.242 | 0.051 ± 0.013 |
| qlm_babi_where_3 | 1000 | 0.201 | 0.175 | 0.026 ± 0.010 |
