# Lexical candidate qualification

**Historical measurements at `5d0161a4`.** Reproduce these repositories with the original engine. See the [native schema experiment](../scripts/qualify/native-lexical/README.md) for current parity, resource costs and remaining verification.

**Current definition `lexical-native-v9`.** It blends the two halves log-linearly, with two exponents for each cell measured by Newton's method on the check stories, bounded, and with a fixed share of the linear blend. These are fitted values, at most 512 of them: two for each cell with at least 30 check events, fitted on at most 2,000 check stories from the last fifth of the stories a fit is given, and each is stated on the `Blend` node with its events. Stories outside the fit are never read, and no network is trained. The sharpness of 1.5 and the share of 0.1 are supplied. The synthetic ladder, conformance reference, control records, public fixture and exchange digest were regenerated under v9. On the synthetic ladder it is worse than v8 at 1,000 and 10,000 stories. See [the v9 measurements](../scripts/qualify/native-lexical/blend.md#a-log-linear-blend-lexical-native-v9).

**Previous definition `lexical-native-v8`.** It blends the word and span halves by weights measured on the check stories by deleted interpolation, one weight for each cell of the two halves' largest probabilities, at most 256 fitted values. See [the v8 measurements](../scripts/qualify/native-lexical/blend.md).

**Previous definition `lexical-native-v7`.** Its span half is Kneser-Ney over every permitted span, with continuation counts stated on each span, and a story layer reads the prefix. The screen is still measured and stated, and decides contribution and the proposers, but no longer which spans vote in the joint prediction. See [the v7 measurements](../scripts/qualify/native-lexical/kneser-ney.md).

**Previous definition `lexical-native-v6`.** It stores each word context reached at least twice as a graph node, with its byte, its following counts and a link to the context it extends, and stops contexts reached once from voting. Opening reads no story text to predict. Predictions change, by the measured amount: every row and offer equals the v5 text index with contexts reached once excluded. The control records, public fixture, synthetic ladder and conformance reference were regenerated under v6, and each difference is reported where it is used.

**Introduced with `lexical-native-v5`.** It states each span by its first byte and a link to its parent, identifies spans by the inventory slot they were admitted at and derives contribution from the stated evidence under the stated rule. Predictions, counts and proposals equal v4. The synthetic ladder was regenerated under v5 and differs from v4 only in its pins and storage. Statements below about v4 hold for v5.

**Introduced with `lexical-native-v4`.** It adds the word and prompt sources to the graph and leaves every prediction as it was under v3. The control records, public fixture and synthetic ladder were regenerated under v4 and differ from v3 only in their pins. Statements below about v3 measurements hold for v4.

**Introduced with `lexical-native-v3`.** The screen compares a key with the shorter suffixes that passed, the predictor node declares every supplied parameter, and opening a revision takes its stored evidence as stated while `verify` replays it. The control records, public fixture, statistical study and synthetic ladder below were rerun under v3 and say so. The natural-corpus tables were measured at `5d0161a4` and have not been rerun. The [v3 study](../crates/qlm-lexical/STATISTICS.md#deployed-comparator-lexical-native-v3) found the change of comparator does not reduce false admissions.

**Experimental only.** The graph replay checks pass locally on Apple silicon. The current rule admits spans on every independent-letter corpus tested. Retention alone cannot establish that the learner discovered a useful dependency.

## What does a retained span authorise?

This review covers the lexical model, which every build includes and which is selected separately. The default learner stays unchanged. The current rule remains available for measurement, with no independent scientific promotion.

| Question | Current behaviour |
| --- | --- |
| What was observed? | The pinned pages preserve the original story bytes and occurrence ranges. |
| What is retained? | The index reconstructs all suffix keys with at least four fit occurrences, including rejected keys. |
| What can contribute? | Since v7 every recorded key that has not been withdrawn takes part in the joint predictor at matching prefixes, and its Kneser-Ney weight decides how much it counts. `Evidence.contributes` means the key passed the local screen and has not been withdrawn. It selects the keys behind the utility and longest proposers and the controls. The frequency proposer can also consult recorded keys that failed the filter. |
| What does `Evidence.passes_screen` mean? | At least two checks and more than one bit saved locally. This field records a screening result. Independent confirmation of a relationship remains open. |
| What may execute? | The supplied predictors run within the lexical candidate. Withdrawal disables a selected key while retaining its evidence. No span becomes a standalone executable program. |
| What may guide later discovery? | There is no grant to use these keys as verified computations in subsequent search. |

The pages-v3 ledger stores the local screen as one byte. Its existing Core label `Qualification` and the `qualified` counts in frozen research reports refer only to that screen. No extra grants or independent qualification records exist in the lexical model. The Rust and demo interfaces expose `passes_screen` and `contributes`.

A stronger claim would need a separate decision bound to the producer, consumer, allocation, scoring objective and continuation. Group by independent story origin and exclude every ancestor of the label producer, including any selection, screening and calibration fits. Count all tested candidates, including rejections. Grouped tests of directional wins and total bits saved answer different questions. Any change to the deployed mixture or downstream policy needs its own confirmation.

## How selective is the rule?

The [Rust diagnostic](../crates/qlm-api/examples/lexical_qualification.rs) fits 100 stories of 128 ASCII bytes for each seed from 1 through 64. The two null generators draw letters a–h independently with uniform or inverse-rank frequencies. The positive control follows an eight-letter cycle with random starting points. Stories have fixed lengths and an explicit stop, so boundary effects and frequency estimation can still matter.

The first 80 stories supply candidates. The next 20 supply checks. A key counts once per fit even if it occurs many times. The table aggregates the [192 fit records](../scripts/qualify/lexical/controls.jsonl), refitted under v3, v6, v7, v8 and v9, with every retained and recorded count unchanged. Under v2 the retained counts were 3,743, 4,379 and 1,024. Recorded and retained counts are split by key length in each record.

| Corpus | Fits retaining any span | Retained / recorded keys | Fits retaining `a` | Helped / hurt on further draws |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 64/64 | 3,768 / 98,068 | 12 | 11 / 1 |
| Inverse rank | 64/64 | 4,685 / 116,898 | 42 | 35 / 7 |
| Cycle | 64/64 | 1,026 / 8,192 | 64 | 64 / 0 |

For an exploratory follow-up we fixed the key `a`. Wherever retained, we withdrew only that key, scored 20 further stories from seed + 10,000 with and without it, then restored it. “Helped” counts fits where enabling it reduced total bits across the 20 stories. Under v9 the enabled key saved 6.91 bits across 30,720 uniform bytes, 56.89 across 107,520 inverse-rank bytes and 190.88 across 163,840 cycle bytes, including stop costs. Under v8 the figures were 19.97, 107.29 and 183.77, and under v7 65.66, 295.30 and 151.41, with 12 / 0 and 42 / 0 helped and hurt in the null worlds. Under v6 they were 1.13, 12.89 and 177.28, with 6 / 6 and 32 / 10 helped and hurt in the null worlds. Cycle strings can recur exactly. Under v7 withdrawing `a` leaves a gap in the Kneser-Ney chain: the spans that extend it fall back to the empty context, which has no continuation counts of `a`'s length. So in the null worlds the key now always helps, and this intervention measures the chain's completeness as well as the key's information. These conditional totals measure a single intervention and cannot estimate the contribution of all spans.

Many candidates compete on a small check set. The four-occurrence minimum, two-check minimum, one-bit threshold, 16-byte span limit, 128-byte lookup bound, Kneser-Ney discounts, story parameters, the blend's 16 × 16 cells and 30-event minimum, the blend's sharpness of 1.5 and linear share of 0.1, and 1e-8 floor are supplied choices. The blend's exponents are fitted. Neither the repeating [teaching fixture](../examples/data/vocabulary.txt) nor these controls justify their values. A replacement rule needs independent calibration, a matched simpler predictor and a new confirmation population.

## Which part of the predictor helps?

The short answer is that historical byte spans help. Under v3 the one-bit filter scores slightly better than using every recorded span on ordinary text. A filter strict enough to stop chance admissions gives up nearly all of that help.

### v3: the one-bit screen, every recorded span and a fitted candidate charge

The [v3 record](../crates/qlm-lexical/evidence/v3/charge.jsonl) repeats the follow-up below on the same four groups of stories: four independent 1,000-story fits, each scored on its next 100 distinct stories, 304,999 bytes in all. These are development measurements on stories used in earlier research.

| Training offset | One-bit screen | Every recorded span | Words and prompt only | Candidate charge, fitted | Keys passing: one bit / charge |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | **1.29422** | 1.29550 | 1.35416 | 1.37995 | 19,996 / 2,673 of 305,339 |
| 40,000 | **1.45610** | 1.46165 | 1.57481 | 1.54263 | 17,834 / 2,516 of 266,229 |
| 60,000 | **1.40850** | 1.41336 | 1.49920 | 1.49871 | 18,515 / 2,524 of 286,439 |
| 80,000 | **1.37205** | 1.37714 | 1.44851 | 1.45649 | 17,441 / 2,452 of 251,913 |

* **One-bit screen against every recorded span.** The screen won 235 stories and lost 165, saving 1,303 bits overall, and had the lower bits per byte in all four fits. Under v2 the same contrast was 202 to 198 with 197 bits lost. The only change between them is the comparator: a key is now measured against the shorter suffixes that passed.
* **Candidate charge as the fitted rule.** The threshold was one bit plus log2 of the recorded keys, about 19 bits, and each key was compared with the shorter suffixes that passed that threshold. It lost to the one-bit screen on **400 of 400** stories, costing 26,484 bits. Against words and prompt alone it won 188 and lost 212, a net gain of 245 bits in 304,999 bytes, which is no measurable help.

The charge is the only rule measured here that made no false admission in the synthetic worlds. On ordinary text it removes almost all of the benefit of spans. The two goals pull apart: a key that passes one bit is useful to the predictor on average, and is not thereby shown to be real structure. The standard rule therefore stays at one bit, and "passes the screen" keeps its narrow meaning. Reproduce with `cargo run --release --locked -p qlm-lexical --example charge -- "$TRAIN" NEW_DIRECTORY`.

### v4: what each word source is worth

The [v4 record](../crates/qlm-lexical/evidence/v4/sources.jsonl) uses the same four fits and 400 held-out stories. For each source it gives the stated evidence (bits saved over the earlier sources in the word estimate alone, on 128 check stories) and the cost of the joint prediction with that one source withdrawn. With every source permitted the pooled score is 1.3861 bits per byte.

| Source | Stated gain, four fits | Bits per byte when withdrawn | Stories worse / better | Bits lost |
| --- | ---: | ---: | ---: | ---: |
| `history-0` | 234,910 to 315,899 | 1.5435 | 400 / 0 | 48,011 |
| `history-1` | 43,133 to 62,937 | 1.4437 | 399 / 1 | 17,562 |
| `history-2` | 4,901 to 8,409 | 1.4015 | 388 / 12 | 4,701 |
| `history-3` | -516 to -148 | 1.3913 | 319 / 81 | 1,586 |
| `prompt` | 5,522 to 11,727 | 1.4494 | 372 / 28 | 19,290 |

Every source helps the joint prediction. `history-3` has a negative stated gain in all four fits and still costs 1,586 bits when withdrawn, with 319 of 400 stories worse. The word estimate alone is therefore the wrong place to decide whether a source votes, and v4 does not use it to decide. On the two small repeated fixtures the `prompt` source has a negative stated gain (−1.0 and −18.1 bits); its effect on the joint prediction there was not measured. Reproduce with `cargo run --release --locked -p qlm-lexical --example sources -- "$TRAIN" NEW_DIRECTORY`.

### v4: the default learner's plan names the same word contexts

The owner's chosen way to combine the two learners is for Foundation's learned address plan to decide which earlier positions count, and for the lexical model to count and spell the bytes that followed. As a first measurement the default learner was fitted on the same four 1,000-story groups. The [record](../crates/qlm-lexical/evidence/v4/foundation-plan.jsonl) holds each plan with its search and check gains. No story text is recorded.

| Fit | First program, search / check bits | Second, search / check bits | Third, search / check bits | Uses the current story |
| --- | --- | --- | --- | --- |
| 20,000 | previous word, 7,767 / 4,638 | previous two words, 2,113 / 1,275 | previous three words, 101 / 75 | yes |
| 40,000 | previous word, 7,745 / 5,021 | previous two words, 1,832 / 1,278 | previous three words, 92 / 51 | yes |
| 60,000 | previous word, 9,247 / 6,218 | previous two words, 1,859 / 1,170 | previous three words, 87 / 50 | yes |
| 80,000 | previous word, 7,789 / 4,893 | previous two words, 2,114 / 1,311 | previous three words, 96 / 55 | yes |

In all four fits the plan is the same three programs: the word one back, then jointly the words one and two back, then one, two and three back, each matched at its own distance. The learner chose each from the twelve window operations on offer, and each extension from 24 candidates, and all passed its check. It also chose to count earlier rows of the current story. These are the contexts the lexical model is supplied as `history-1`, `history-2`, `history-3` and `prompt`. `history-0`, the partial word alone, has no counterpart: the default learner does not see inside a word.

So on these stories the supplied history sources agree with what the default learner acquires and qualifies for itself, including the three-word context whose stated gain in the lexical word estimate is negative. The two differ in what they match. Foundation matches whole words from a vocabulary fixed after 60 stories, with one bucket for every other word. The lexical sources match spellings. This measurement does not show that a lexical model driven by the plan predicts the same bytes, because that model has not been built. It shows that on this data the step would change where the three sources come from and not which contexts they are. Reproduce with `qlm fit` and `qlm info` on each group, with `--format nul`.

### Earlier measurements

All arms start from the same pinned graph within a fit. Every score includes whitespace and one story stop per original string. Lower bits per UTF-8 byte is better. The [first panel](../scripts/qualify/lexical/ladder.json) contains 100 rehearsal stories. The [replication](../scripts/qualify/lexical/replication.jsonl) pools 304,999 bytes from **four independently fitted models**, each trained on 1,000 stories and tested on another 100. The [protocol](../scripts/qualify/lexical/replication.md) was fixed before the follow-up run. Origins are distinct after collapsing whitespace and lowercasing within this study. All came from an existing training archive. These are development measurements, with no claim of a blind external result.

| Scoring arm | First 100 | Follow-up 400 | Same 400 with shuffled word order |
| --- | ---: | ---: | ---: |
| Uniform over legal byte events and stop | 7.50042 | 7.49799 | 7.49799 |
| Smoothed byte frequencies | 4.37783 | 4.42644 | 4.42644 |
| Pruned interpolated byte four-gram | 1.96937 | 1.93278 | 2.17159 |
| Spans disabled, half the mass stays with byte frequencies | 2.12471 | 2.12964 | 2.60648 |
| Spans disabled, all mass to words and prompt | 1.47803 | 1.47376 | 2.06351 |
| Shuffled span permissions | 1.45581 | 1.44350 | 2.03898 |
| Candidate-count penalty | 1.51822 | 1.48548 | 1.99349 |
| Every recorded span | **1.42218** | **1.39040** | 2.04017 |
| Current one-bit filter | 1.43877 | 1.39105 | **1.96180** |

The comparison uses the same UTF-8 constraints, floor and normalisation. The four-gram blends all recorded suffixes up to length three with the frequency background. All recorded spans have at least four fit occurrences. The half-mass control skips every span update while preserving the original equal interpolation. The words-and-prompt control removes that interpolation too. The shuffled arm permutes qualification flags within key length and binary fit-count buckets, using seed 17. This preserves the number of grants in each bucket. The count penalty requires over 1 + log2(number of recorded keys) bits and at least two checks. These are read-only scoring interventions. None changes the graph or the behaviour of normal prediction.

For the shuffled-text column, shuffle words separately within each story before fitting and testing. Seeds 101 and 202 keep the two streams separate. This preserves each story's spelling histogram, whitespace order and byte count. Within-word structure survives, so this is a word-order control. The [first shuffled panel](../scripts/qualify/lexical/permuted.json) is available separately.

| Follow-up training offset | Full | All recorded | Full wins / losses | Full wins after shuffling words |
| ---: | ---: | ---: | ---: | ---: |
| 20,000 | 1.29815 | 1.29550 | 51 / 49 | 100 |
| 40,000 | 1.46139 | 1.46165 | 51 / 49 | 100 |
| 60,000 | 1.41381 | 1.41336 | 46 / 54 | 100 |
| 80,000 | 1.37707 | 1.37714 | 54 / 46 | 100 |

The full learner beat fixed-share withdrawal on 400/400 stories and the words-and-prompt control on 390/400. Against all recorded spans it won 202 and lost 198, costing 197 extra bits overall. The first panel's 30 wins and 70 losses against all recorded spans did not repeat. On the shuffled text the full learner saved 23,902 bits against all recorded spans, winning **400/400**. Both training and test word order were shuffled, so this establishes an advantage under that perturbation. Transfer of a single unchanged model to shifted input remains untested. These contrasts depend on the distribution of contexts and the treatment of displaced probability. The count penalty lost to the original rule on all 400 intact stories.

In the first natural fit 20,662 of 294,837 recorded spans passed the original rule and 2,777 passed the count penalty. The nine-arm run including fit and open took 2.00 s with 201 MB peak resident memory on one Mac. Neither those retention counts nor an earlier count of 919,932 at 100k estimates how many relationships will independently reproduce.

## Why does the uniform reference cost less than eight bits?

An unconstrained code over 256 bytes costs **8 bits per byte** when the decoder already knows the length. Adding an equally likely 257th stop symbol and paying for 400 stops over 304,999 bytes would cost **8.01612** bits per byte.

The table measures a different reference. It knows the input is valid UTF-8. At a character boundary the decoder can accept 128 ASCII bytes, 51 possible lead bytes and one stop. Inside a character it permits only valid continuation bytes and forbids stopping. Ordinary continuations have 64 choices. After E0, ED, F0 or F4 the first continuation has 32, 32, 48 or 16 choices respectively. The same floor on every legal outcome preserves uniformity.

The [independent recount](../scripts/qualify/lexical/uniform.json) found 304,644 events with 180 choices (including 400 stops) and 755 with 64 choices. No restricted first continuations occurred. The resulting cost is `(304644 × log2(180) + 755 × log2(64)) / 304999 = 7.49798555`. This saving comes from the encoding constraint. It requires no learned language knowledge.

## False discoveries and sensitivity

The [independent lexical study](../crates/qlm-lexical/STATISTICS.md) fixes a family of overlapping candidates per world, separate random streams for calibration, confirmation and future stories, and explicit populations with known dependencies. A false discovery is defined relative to the planted incremental relationship. Its mean proportion is calculated across entire worlds, counting a world with no admissions as zero. Frequency estimation, boundaries and smoothing can change coding cost even without a planted relationship.

Under v3 every null world still contains false admissions, and the order-two mean false discovery proportion rose from 32.04% to 46.94%. The figures in this paragraph are the v2 run. In the [canonical replication](../crates/qlm-lexical/evidence/canonical/statistics.json), all 64 independent uniform and all 64 harmonic worlds contained false admissions under the current rule. Mean false discovery proportions were 32.04% for order two, 86.75% for common plants and 88.62% for rare plants. The original rule recovered 463/512 rare plants. The count penalty showed no false admissions in those samples but found only 168/512 rare plants. The independently calibrated maximum recovered 369/512 and made false admissions in 4/64 harmonic, 4/64 permutation, 7/64 order-two and 1/64 common worlds. It made none in the 64 uniform or 64 rare worlds. Both alternative screens recovered every order-two and common plant.

The span checks share outcomes with their shorter suffixes. Qualification uses a separate slice from discovery, but the final predictor re-estimates counts on both. These dependencies prevent treating suffix hits as independent replications. Learn pairs the final scores by story. Choosing a policy on these results would require fresh evidence before deployment. No alternative is promoted.

## What was verified?

| Measurement | Scope |
| --- | --- |
| Default `qlm-foundation/2` | Seven equal JSON result objects against `b6749470` in the [cold lifecycle](../scripts/smoke.sh). [Digests](../scripts/qualify/lexical/lifecycle.json) cover fit, prediction, generation, evaluation, append, child and parent reopen. Python, RPC and HTTP conformance covers this learner only. |
| Lexical surface | Rust API, CLI and native Workbench lab. The [CLI demo](tokenization.md) checks the 257 outcomes at one prefix, the selected key itself. |
| Wider restoration | [controlled_lifecycle](../crates/qlm-api/src/tokenization.rs) compares every output bit after restoring `un` at 487 prefix visits across ten fixture lines and three probes, including repeated empty prefixes and partial UTF-8. Withdrawal must change at least one row and each changed prefix must end in `un`. |
| Current graph | [Tests](../crates/qlm-lexical/src/tests.rs) count declarations and uses against traversal from authority, check exact page boundaries and growth, compare a paged append to fresh fit, shrink the ledger and reject an injected orphan. Parent revisions remain accessible. Historical storage remains allocated. |

### Reproduce with the checkout

Run from the workspace root. The independent letter controls require no corpus download. The full run creates 192 small local repositories. For the default comparison set `BASE` to the release CLI built from a separate checkout of `b6749470`.

```bash
d=$(mktemp -d)
s=scripts/qualify/lexical
cargo test --locked --release -p qlm-lexical
cargo test --locked --release -p qlm-api controlled_lifecycle
cargo build --locked --release -p qlm-api --example lexical_qualification
x=target/release/examples/lexical_qualification
"$x" controls "$d/runs" 64 > "$d/results.jsonl"
python3 -B "$s/verify.py" "$d/results.jsonl"
python3 -B "$s/verify.py"
"$x" public "$d/toy.db" > "$d/toy.json"
cmp "$s/public.json" "$d/toy.json"
cargo build --locked --release -p qlm-cli
python3 -B "$s/verify.py" "$BASE" target/release/qlm > "$d/default.json"
cmp "$s/lifecycle.json" "$d/default.json"
```

The [public combination fixture](../scripts/qualify/lexical/public.json) was refitted under v3. Under v5 only its pin changed. Under v6 the word half changed and the fixture was regenerated. The full arm and the shuffled arm differ from [the original receipt](https://github.com/chrishayuk/qlm/blob/5d0161a48ac21c2092b014fef49d4ab4594c7415/scripts/qualify/lexical/public.json). It holds out every eleventh combination of supplied names, actions and objects, starting at zero. It trains on 454 combinations and scores 46. Under v9 every arm that blends the two halves changed and the fixture was regenerated. The full learner scores 0.59888 (0.66131 under v8, 0.64502 under v7, 0.77427 under v6, 0.77587 under v5, 0.82377 under v2) versus 0.59937 for all recorded keys (0.66882 under v8, 0.63597 before) and 0.62287 for words and prompt alone, unchanged. On this small adverse example v8's linear blend was worse than v7's fixed one, and v9's is better than both. The arms that keep a subset of spans are worse since v7, because a subset leaves gaps in the Kneser-Ney chain: the charged arm 0.85517 (1.31490 under v8, 1.25337 under v7, 0.86422 under v6) and the shuffled arm 0.78274 (1.21222, 1.17074, 0.76078). Spans off scores 0.92593 (1.57489, 1.45341, 1.50240). It passes 144 of 9,442 recorded keys, as under v5 and v6, against 136 under v2. This small adverse example exercises every arm without private text. Run the separate [calibration and confirmation procedure](../crates/qlm-lexical/STATISTICS.md) for the independent synthetic families.

## External inputs and limits

The following observations used previously exposed inputs. Only aggregates, fingerprints and the procedure are included. The original stories, prompts and predicted rows remain private.

* **Complete text.** A fit on the first 1,000 training stories scored 100 other rehearsal stories at **1.438766 bits per byte**. The [record](../scripts/qualify/lexical/natural.json) includes 71,982 bytes and 100 stops costing 389.55 of 103,565.28 bits. Story identities were distinct after folding case and whitespace. All 100 occur in the larger training stream. This is a held-out measurement for the 1,000-story fit only.
* **Scale and cold replay.** A separate direct fit on all 100,000 stories produced a new revision pin. A separate process reopened it. On 1,044 exposed prompts, the ordered proposals and all 257 probabilities per prompt agreed with the archived reference at `c865be85` after excluding the changed proposal pin. [Fingerprints](../scripts/qualify/lexical/replay.json) identify the inputs and result. One local direct build took 36.95 s and peaked at 5.61 GB. One reopen plus replay took 37.80 s and peaked at 4.83 GB. This tests reconstruction and cost. It measures neither predictive accuracy nor the quality of generated stories.

To repeat these measurements with access to the matching inputs, use the same shell and set `TRAIN` to the ordered NUL-separated stream without a trailing separator, `HELD` to the JSON array of 100 stories and `INPUTS` to the JSON array of 1,044 prompts. Verify their SHA-256 values before comparing results.

```bash
shasum -a 256 "$TRAIN" "$HELD" "$INPUTS"
"$x" natural "$d/small.db" "$TRAIN" "$HELD" > "$d/natural.json"
cmp "$s/natural.json" "$d/natural.json"
for mode in ladder permuted; do
  "$x" "$mode" "$d/$mode.db" "$TRAIN" "$HELD" > "$d/$mode.json"
  cmp "$s/$mode.json" "$d/$mode.json"
done
python3 -B "$s/replicate.py" "$x" "$TRAIN" "$HELD" > "$d/replication.jsonl"
cmp "$s/replication.jsonl" "$d/replication.jsonl"
python3 -B "$s/uniform.py" "$TRAIN" "$HELD"
pin=$("$x" scale "$d/big.db" "$TRAIN")
echo "$pin"
for i in 1 2; do
  "$x" replay "$d/big.db" "$pin" "$INPUTS" > "$d/$i.jsonl"
done
cmp "$d/1.jsonl" "$d/2.jsonl"
shasum -a 256 "$d/1.jsonl"
```

## One representation and portable replay

Every new lexical fit uses pages-v3, even for one empty story. The definition records the exact pure Rust `libm` version used for qualification, witness checks and scoring. Earlier experimental definitions require the frozen worker at `c865be85`. Keep the original graph and pack together. No historical loader is present.

The 1,000-story fit, open and 100-story scoring run took 1.91 s and 213 MB peak with the original small layout, 1.21 s and 209 MB with pages alone, then 0.94 s and 206 MB with pinned logarithms. These are single local observations with warm caches possible. Total bits and stop costs agreed exactly. The evidence digest changed with arithmetic. Probability and proposal fixtures retain their original expected values.

The [exchange example](../crates/qlm-api/examples/lexical_exchange.rs) fits a public lesson including NUL, Unicode and mixed line breaks. Under v6 a macOS ARM64 host and an emulated ARM64 Linux guest using musl each fitted it and opened the other's actual database, and both produced the same pin and digest. [The v9 pin and digest](../scripts/qualify/lexical/exchange.txt) were recorded on a macOS ARM64 host, which fitted, reopened and replayed it. The Linux and Windows exchange under v9 is the hosted workflow's. Reopen checks the whole ledger. The digest includes spelling identities, 257-way rows at every byte boundary of the selected strings, scores and an audited gain. No tolerance is used. This small fixture stored its state in the database. The [workflow](../.github/workflows/lexical-exchange.yml) exchanges the complete directory across macOS, Linux and Windows. Check the hosted exchange results for the exact revision under review.

Run on each host, copy the other host's entire `fixture` directory to `peer`, then run the last three commands.

```bash
cargo build --locked --release -p qlm-api --example lexical_exchange
worker=target/release/examples/lexical_exchange
mkdir fixture
"$worker" fixture/model.db > fixture/receipt
read -r pin digest < peer/receipt
"$worker" peer/model.db "$pin" > replay
cmp peer/receipt replay && cmp fixture/receipt replay
```
