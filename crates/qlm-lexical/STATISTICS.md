# Independent span qualification protocol v1

This is a synthetic investigation of the frozen 126a4f98 rule. No result authorises execution. All methods, seeds, controls and partitions below are fixed before observing the panels. Test 64 independent corpora per family per designated partition. Derive disjoint deterministic streams by SHA-256 of protocol, family, partition and world index. Use 80 discovery stories and 20 ordered qualification stories in each fit. All overlapping keys and their shared shorter ancestors within one corpus are a single dependent family. Never use individual suffix hits as independent trials.

## Truth

Draw lengths geometrically with a constant 1/128 stop probability before each symbol, including the first. A length above 8,192 fails the run. For uniform and harmonic independent letters a–h, no suffix improves the population conditional law. A third diagnostic shuffles all bytes in each set of repeated, hand-authored English lines and preserves the full histogram and story lengths. This finite permutation control has dependence and fixed boundaries. It is a stress control, not an independent letter process.

Three positive controls have a stationary uniform initial history. In the order-two process a letter follows the letter two positions back plus one modulo eight with probability 7/8 and otherwise is uniform. The common plant uses this rule only when the preceding letter is b. The rare plant copies the letter three positions back plus one only when the last two are bc. Each transition averages to uniform over its oldest conditioning letter. Consequently shorter contexts have the same conditional law as their proper suffix and longer contexts add no population information. Exact incremental positives are the 64 length-two keys, eight x-b keys, or eight x-b-c keys respectively. All other admissions are false for this structural test. This label does not say whether a finite-sample estimator can outperform another through shrinkage.

## Frozen comparisons

* Run the entire graph learner on every world. Record its original decision and total gain in bits over all checks, including candidates that fail the two-check minimum.
* Diagnostic alternatives retain the two-check minimum and positive gain strictly above one bit plus log2 of all tested candidates, or above a calibrated maximum threshold. The count charge is a heuristic. Neither score is a likelihood-ratio test against a known null.
* Use only the three null calibration families. For each take the 62nd smallest of 64 within-world maxima over candidates with at least two checks, bounded below by one bit. Take the largest of these three thresholds. Freeze before opening any confirmation partition. This order statistic targets 5% family exceedance under exchangeability with that null generator. It does not guarantee control in mixtures or other populations. Report all arms even on failure.
* In untouched confirmation repeat all three null and three positive families. Report worlds with any false grant, false and true admissions, mean per-world false discovery proportion (zero when none), sensitivity against all planted keys including undiscovered keys, and support-eligible counts. Resample whole worlds for descriptive 95% intervals. Zero observed false worlds has an exact one-sided 95% upper bound of 1 − 0.05^(1/64).
* For the original gate choose at most one highest-gain admitted key per fit with byte-ascending ties. Freeze it and its entire model, withdraw that key only, and compare complete predictions including stop on 24 new stories from the independent future stream. Preserve every zero. Mark absent interventions explicitly. New origin outcomes are paired by story. Report gross gain and loss bits, never select a new rule using these stories. Shared ancestry remains grouped by training world. This is a single-key follow-up and cannot measure the benefit of wholesale gate replacement.

The frozen generator and domain scorer live in examples/statistics. The statistical summaries are reports only. No private observations, RELATE, INVENT, five-gram, hybrid, or learned ranker enter this experiment. A changed predictor or retuned gate requires new confirmation.

## Frozen run at 2d69f57a

[Machine-readable results](evidence/v1/statistics.json) retain every arm, gross gains and losses, timings and descriptive intervals. Each cell below reports the number of 64 confirmation worlds with at least one false admission, then true admissions among all planted keys. The permutation row counts all admissions as departures from its null control. It has a fixed histogram and dependent draws.

| Family | Original | One bit plus log2 M | Calibration maximum | True keys |
|---|---:|---:|---:|---:|
| Uniform | 64 / 0 | 0 / 0 | 1 / 0 | 0 |
| Harmonic | 64 / 0 | 0 / 0 | 2 / 0 | 0 |
| Permuted text | 64 / 0 | 0 / 0 | 2 / 0 | 0 |
| Order two | 64 / 4096 | 0 / 4096 | 1 / 4096 | 4096 |
| Common | 64 / 512 | 0 / 512 | 0 / 512 | 512 |
| Rare | 64 / 453 | 0 / 176 | 0 / 342 | 512 |

The calibration cutoff was 6.341853310469081 bits. With no false worlds out of 64, a one-sided 95% binomial upper bound is still 4.57%. Both alternatives rescore the same observed evidence. Their operational effects remain unmeasured.

Mean within-world false discovery proportions for the original rule were 32.23% on order two, 86.88% on common and 88.22% on rare. Only 471 of the 512 rare keys met discovery and check support. The count penalty retained 34.38% of all planted rare keys, versus 66.80% for the calibrated screen. Stronger screening costs genuine sensitivity.

On independent future stories the highest-gain original admission cost 40.25 bits across uniform fits, 31.13 bits across harmonic fits and 61.70 bits across permutation fits. It saved 1459.95, 3954.28 and 561.67 bits respectively on the three positive processes. The follow-up compares one key against its own withdrawal under the original mixture. It cannot identify a natural-language false discovery rate. The earlier 100k retention count has no independent true-positive interpretation.

Reproduce from the root at the recorded revision with `cargo run --release --locked -p qlm-lexical --example statistics -- target/new-study`. Each invocation requires an unused directory. The output retains per-world totals, calibration threshold, grouped story-level intervention receipts and summaries. Runtime and cost columns vary by machine.

## Independent canonical layout replication

At the canonical revision based on 804662ba, rerun the identical protocol with worlds 10000–10063 for both calibration and confirmation and fresh future origins. All three partition names remain in seed derivation. The candidate-count diagnostic now uses the same pinned software logarithm as the model. Refuse if enumeration from raw positions disagrees with the learner's full inventory. Keep both runs independently, use no previous calibration threshold and report any loss of selectivity or sensitivity. The output directory argument at this checkout selects this replication only.

The [replication results](evidence/canonical/statistics.json) at `07ffac22` give a fresh cutoff of 5.905544664357672 bits. The original rule again made false admissions in all 64 worlds of each family. The count charge made none in these runs. This does not make the charge a guarantee. The maximum screen made false admissions in 0 uniform, 4 harmonic, 4 permutation, 7 order-two, 1 common and 0 rare worlds. The last result illustrates why complete-null calibration cannot justify error control in a mixture.

| Canonical confirmation | Original | Count charge | Maximum screen |
|---|---:|---:|---:|
| Order two recovered | 4096/4096 | 4096/4096 | 4096/4096 |
| Common recovered | 512/512 | 512/512 | 512/512 |
| Rare recovered | 463/512 | 168/512 | 369/512 |
| Order-two mean false discovery proportion | 32.04% | 0% observed | 0.26% |
| Common mean false discovery proportion | 86.75% | 0% observed | 0.17% |
| Rare mean false discovery proportion | 88.62% | 0% observed | 0% observed |

The highest-gain original key cost 26.68, 19.96 and 54.24 aggregate bits across the three null follow-ups and saved 1335.95, 4096.41 and 609.14 across the positive families. Each `evidence` directory contains compressed per-world and per-origin JSONL receipts, including ties. Learn independently reconciled the 240 origin deltas in the first two original worlds per independent-letter or planted family. A story with zero net effect stays in the denominator. Sparse non-tied signs can coexist with substantial gains on a few stories. No threshold was promoted.

## Deployed comparator, lexical-native-v3

Through v2 the screen compared each key with a chain of every shorter suffix, while the predictor blends only those that passed. v3 measures against the chain the predictor blends. The one-bit threshold, the two-check minimum and the protocol above are unchanged. The question was whether the mismatch explained the false admissions. It does not.

The [v3 results](evidence/v3/statistics.json) rerun worlds 10000–10063 with the same generators and seeds as the canonical replication, so the two runs are paired by world. The fresh calibration cutoff was 6.1278046999411995 bits.

| Confirmation family | Worlds with a false admission, v2 / v3 | False admissions, v2 / v3 | Planted keys recovered, v2 / v3 | Mean false discovery proportion, v2 / v3 |
|---|---:|---:|---:|---:|
| Uniform | 64 / 64 | 3478 / 3404 | none planted | 100% / 100% |
| Harmonic | 64 / 64 | 4319 / 4655 | none planted | 100% / 100% |
| Permuted text | 64 / 64 | 1070 / 1155 | none planted | 100% / 100% |
| Order two | 64 / 64 | 1956 / 3665 | 4096 / 4096 of 4096 | 32.04% / 46.94% |
| Common | 64 / 64 | 3541 / 3619 | 512 / 512 of 512 | 86.75% / 87.11% |
| Rare | 64 / 64 | 3697 / 3634 | 463 / 463 of 512 | 88.62% / 88.44% |

Every null world still admits spans. Order two is worse. A likely reason, not tested here, is that once a failed shorter suffix no longer moves the comparison, more of its extensions clear one bit against the older estimate. Sensitivity is unchanged. The single-key follow-up on future stories cost 24.91, 11.97 and 54.96 aggregate bits on the uniform, harmonic and permutation fits, and saved 1314.57, 4031.31 and 656.71 on order two, common and rare. Under the v3 measurements the count charge made no false admission in any family and recovered 165 of 512 rare keys. The calibrated maximum made false admissions in 0 uniform, 1 harmonic, 3 permutation, 5 order-two, 2 common and 0 rare worlds and recovered 358 rare keys.

What the change buys is consistency: a recorded gain now refers to the estimate the predictor uses, and the [naive enumeration test](src/tests.rs) states that definition independently. It is not a fix for selectivity. Thousands of candidates still meet a fixed one-bit threshold on twenty check stories. A threshold that accounts for the number of candidates was then fitted on ordinary stories and not promoted.

### Candidate charge on held-out stories

The count charge was the owner's chosen candidate for a replacement rule, subject to its cost on held-out text. The [measurement](evidence/v3/charge.jsonl) fits it as the rule, with each key compared against the shorter suffixes that passed the charged threshold, on four independent 1,000-story fits scored on 100 further stories each.

| | One-bit screen | Candidate charge |
|---|---:|---:|
| False admissions, 64 worlds in each of six families | every world | none |
| Rare planted keys recovered | 463 of 512 | 165 of 512 |
| Keys passing on ordinary stories, four fits | 17,441 to 19,996 | 2,452 to 2,673 |
| Held-out bits per byte, pooled over 304,999 bytes | 1.3861 | 1.4730 |
| Stories won against the other rule | 400 | 0 |
| Stories won against words and prompt alone | not scored | 188 of 400 |

The charge removes chance admissions and with them nearly all of the predictive value of spans. It is not adopted. The one-bit screen stays the standard rule because it predicts better, not because its admissions are real: on ordinary stories it also beat using every recorded span on 235 of 400 stories. A claim that a particular span is structure still needs its own confirmation on stories the screen has not seen.
