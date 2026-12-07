# cand-eboost-h1-g0-nocache against cand-dv3-ro100k-engine (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 31.116 | 29.714 |
| Exact arithmetic | 0.000 | 0.000 |
| bAbI | 0.000 | 0.000 |
| CLUTRR | 0.056 | 0.037 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.000 | 0.000 |
| GSM8K | 0.000 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.240 | 0.240 |
| LAMBADA | 0.000 | 0.040 |
| tokens_per_second | 943.965 | 798.363 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 0.394 ± 0.296 | 1.150 ± 0.437 | 0.135 / 0.115 |
| pinned_lambada_openai | 0.403 ± 0.104 | 2.042 ± 0.152 | · / · |
| qlm_clutrr | -0.101 ± 0.036 | -0.326 ± 0.109 | 0.025 / 0.460 |
| qlm_prontoqa | 0.011 ± 0.041 | 0.010 ± 0.057 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.005 | 0.013 | -0.008 ± 0.001 |
| pinned_arc_easy | 2376 | 0.262 | 0.261 | 0.000 ± 0.001 |
| qlm_babi_where_1 | 1000 | 0.203 | 0.347 | -0.144 ± 0.014 |
| qlm_babi_where_2 | 1000 | 0.170 | 0.293 | -0.123 ± 0.015 |
| qlm_babi_where_3 | 1000 | 0.146 | 0.201 | -0.055 ± 0.014 |
