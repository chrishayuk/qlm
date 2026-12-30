## 3. Deciding which evidence to buy

An independent dense generator stores hidden transition tables. I retained each distinct primitive string among the shortest fitting macro programs. For each of eight candidate worlds I counted how many programs predicted each answer. Minimising the sum of squared counts maximises expected elimination under a uniform prior on these strings. The random control takes the first world of the same freshly generated menu. Neither ranker sees the hidden answer until it selects a world. Stop at zero or one candidate. The test uses new five-state worlds. Training has three possible states at each stage.

| Eight links, four initial answers, 48 fits, single-link dictionary | Exact recovery after at most 8 extra answers | After at most 12 | Mean answers actually used by 12 |
|---|---:|---:|---:|
| Random fresh world | 8.3 | 18.8 | 11.69 |
| Selected fresh world | 45.8 | 97.9 | 9.81 |
| Random six-state world | 75.0 | 93.8 | 8.38 |
| Selected six-state world | 100.0 | 100.0 | 5.71 |
| Random single transition edit | 0.0 | 0.0 | 12.00 |
| Selected single transition edit | 2.1 | 6.3 | 12.00 |
| Selected irrelevant reordering | 0.0 | 0.0 | 12.00 |

At zero extra answers the median pool contained 653.5 strings. Forced answer accuracy was 37.5% and exact program recovery zero. At twelve, selecting fresh ordinary worlds recovered 47/48 programs versus 9/48 for random and gave 99.4% versus 73.0% endpoint accuracy. Even for seven links and four initial demonstrations it recovered 64/64 versus 30/64. But asking about **richer worlds** can dominate ranking. The six-state random strategy beat the ordinary active one at eight questions. The wider generator and the right to request labels are additional information.

For the eight-link panel, a selected one-cell change altered the simulator's answer only 1.42 times on average in twelve attempts, versus 0.40 for random edits. Most edited transitions had no visible effect at the terminal. The sham left the entire candidate set intact. General counterfactual usefulness cannot be inferred from the mere availability of interventions.

The common setup took a median 69 ms. Ordinary active queries took 376 ms and 9,256 candidate–world comparisons versus 353 ms and 1,785 for random, excluding menu generation and initial packing. The active implementation batches the cases. This gain is in labels, with more predictions per label. A separate compressed dictionary omitted the true eight-link program in two of 48 fits. Both ended as wrong singletons with active ordinary queries. The search cannot recover an explanation already excluded from its pool.

**A work ceiling reverses the answer comparison.** In a secondary audit I took the last already scored checkpoint within a common limit of 8, 12 or 24 predictions per initial candidate, retaining the twelve-label ceiling. On ordinary eight-link worlds at the middle limit, active selection could afford 3.31 labels on average and got 61.85% of test answers right. Random could afford 11.69 labels and got 72.96%. Exact program recovery was 20.83% versus 18.75%. With the tightest limit active could ask only once and recovered no exact programs. The loosest limit preserved the original 97.92% versus 18.75% result. These are common ceilings on logical comparisons, not exact wall-time matches. They use existing checkpoints and do not interpolate outcomes. See tables/work.csv.
