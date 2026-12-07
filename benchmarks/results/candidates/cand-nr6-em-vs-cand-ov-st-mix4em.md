# cand-nr6-em against cand-ov-st-mix4em (aggregates only)

| smoke | candidate | baseline |
|---|---|---|
| TinyStories | 19.677 | 19.645 |
| Exact arithmetic | 0.740 | 0.000 |
| bAbI | 0.417 | 0.250 |
| CLUTRR | 0.056 | 0.056 |
| PrOntoQA | 0.540 | 0.540 |
| SVAMP | 0.100 | 0.000 |
| GSM8K | 0.020 | 0.000 |
| MBPP | · | · |
| ARC-Easy | 0.180 | 0.180 |
| LAMBADA | 0.060 | 0.060 |
| tokens_per_second | 684.011 | 728.939 |
| generated_tokens_per_second | · | · |

| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |
|---|---|---|---|
| pinned_arc_easy | 2.986 ± 0.630 | 2.986 ± 0.623 | 0.080 / 0.080 |
| pinned_lambada_openai | 8.351 ± 0.706 | 8.351 ± 0.706 | · / · |
| qlm_clutrr | -0.250 ± 0.075 | -0.250 ± 0.075 | 0.225 / 0.225 |
| qlm_prontoqa | 0.007 ± 0.042 | 0.007 ± 0.042 | 0.000 / 0.000 |

| full split, paired | n | candidate | baseline | difference ± se |
|---|---|---|---|---|
| pinned_lambada_openai | 5153 | 0.045 | 0.045 | 0.000 ± 0.000 |
| pinned_arc_easy | 2376 | 0.267 | 0.268 | -0.000 ± 0.000 |
| qlm_babi_where_1 | 1000 | 0.797 | 0.797 | 0.000 ± 0.000 |
| qlm_babi_where_2 | 1000 | 0.699 | 0.699 | 0.000 ± 0.000 |
| qlm_babi_where_3 | 1000 | 0.397 | 0.397 | 0.000 ± 0.000 |
