# cand-eboost-h1-g1-nocache against cand-dv3-ro100k-engine (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 31.345 | 29.714 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.056 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.240 | 0.240 |
| LAMBADA | 0.000 | 0.040 |
| tokens_per_second | 950.209 | 798.363 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 0.543 ± 0.313 | 1.150 ± 0.437 | 0.115 / 0.115 |
| pinned_lambada_openai | 0.697 ± 0.120 | 2.042 ± 0.152 | · / · |
| qlm_clutrr | -0.120 ± 0.042 | -0.326 ± 0.109 | 0.060 / 0.460 |
| qlm_prontoqa | 0.011 ± 0.041 | 0.010 ± 0.057 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.007 | 0.013 | -0.006 ± 0.001 |
| pinned_arc_easy | 2376 | 0.263 | 0.261 | 0.001 ± 0.001 |
| qlm_babi_where_1 | 1000 | 0.209 | 0.347 | -0.138 ± 0.014 |
| qlm_babi_where_2 | 1000 | 0.175 | 0.293 | -0.118 ± 0.015 |
| qlm_babi_where_3 | 1000 | 0.119 | 0.201 | -0.082 ± 0.013 |
