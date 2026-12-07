# cand-dv3-ro100k-c-engine against cand-dv3-ro100k-engine (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 29.570 | 29.714 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.037 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.240 | 0.240 |
| LAMBADA | 0.040 | 0.040 |
| tokens_per_second | 1081.890 | 798.363 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 1.175 ± 0.450 | 1.150 ± 0.437 | 0.115 / 0.115 |
| pinned_lambada_openai | 2.040 ± 0.152 | 2.042 ± 0.152 | · / · |
| qlm_clutrr | -0.333 ± 0.111 | -0.326 ± 0.109 | 0.415 / 0.460 |
| qlm_prontoqa | 0.011 ± 0.062 | 0.010 ± 0.057 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.013 | 0.013 | 0.000 ± 0.000 |
| pinned_arc_easy | 2376 | 0.258 | 0.261 | -0.003 ± 0.002 |
| qlm_babi_where_1 | 1000 | 0.335 | 0.347 | -0.012 ± 0.009 |
| qlm_babi_where_2 | 1000 | 0.268 | 0.293 | -0.025 ± 0.009 |
| qlm_babi_where_3 | 1000 | 0.190 | 0.201 | -0.011 ± 0.009 |
