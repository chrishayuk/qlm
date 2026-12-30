# Workbench Wave 1 review

This isolated macOS build uses Foundation/2 evidence version 2 at a709526d and Runtime’s separate Wave 1 changes from 5605472d adapted to that head. The public CLI before local signing has SHA-256 `f1d75788826a4a435511cd21a88196aebcab93baf6fbc46f174b9ecc3e605759`. This is a local integration preview. The base worker still advertises 123 entries with one executable protocol.

Keep **Models** and **Corpus** alongside the application. The review build uses its own application support directory, **QLM Workbench Wave 1**. It leaves earlier applications, conversations, model pins and reports in place. Open **Evaluation → Benchmark catalogue** for the current worker. The catalogue controls availability. A score archived under an old ID cannot enable a runner.

[Readiness of all definitions](workbench-readiness.md) · [72-capability register](workbench-acceptance.md) · [General guide](workbench.md)

## Run and inspect a benchmark

The combined worker adds three independent protocol IDs to the original catalogue. The three models share the same vocabulary. Coverage explains why several scores say little about reasoning.

| Protocol | Cases per model | Result at all three scales | Interpretation |
|---|---:|---|---|
| foundation.lt.v1 | 82 | 55 reachable keys, 0 content hits, 0 phrase hits | Ordinary LT-94 prompts. No END or candidate-choice equivalence. Ten interventions and two judged cases excluded. |
| foundation.cap.v1 | 3 | 0 known, 0 scored, accuracy undefined | Canonical first ID. Missing gold has no verdict. Two cases overlap development. |
| foundation.arithmetic.v1 | 1,000 | 0 known, 0 hits | One greedy answer on recovered December 21 prompts. Missing forms count as misses. This does not test arithmetic independently of the vocabulary. |

Select **Run suite** and **Inspect** beside an example. Workbench asks Runtime to replay that exact prompt and rejects a different row pin. In the review, LT-001 stopped at unknown. The expected answer remained visible in Playground. Use **Graph** for ordered evidence. **History → Verify run** recomputes the report at the recorded checkpoint and checks exact response bytes.

![Wave 1 catalogue](workbench-foundation/wave-catalogue.jpg)

[LT-94 ordinary results](workbench-foundation/wave-lt.jpg) · [Canonical CAP coverage](workbench-foundation/wave-cap.jpg)

## Compare scales

Choose **Learning curves → Compare three checkpoints**. Workbench verifies the original TinyStories validation stories 100–199 file against its SHA-256 before scoring. All three public comparisons cover 16,261 targets with 2,825 unknowns. The public report population digest identifies the ordered input separately from the on-disk file digest. Runtime checks the positions. Matching the vocabulary length alone is insufficient.

| Stories | Pin prefix | Bits per target | Perplexity | Top 1 | Top 5 | Top 10 | Inspected | Logical bytes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | 142668c5 | 5.7197 | 52.6997 | 18.97% | 37.20% | 44.73% | 13,774,750 | 217,088 |
| 1,000 | aed76e84 | 4.5003 | 22.6320 | 24.16% | 47.15% | 56.28% | 39,510,750 | 1,990,656 |
| 10,000 | c285c171 | 3.7289 | 13.2585 | 29.94% | 54.68% | 63.53% | 326,244,683 | 17,576,600 |

| Change | Lower target loss | Higher target loss | Equal |
|---|---:|---:|---:|
| 100 → 1,000 | 11,645 | 4,616 | 0 |
| 1,000 → 10,000 | 10,713 | 5,548 | 0 |
| 100 → 10,000 | 13,382 | 2,879 | 0 |

Choose a pair and search by validation story. Δ bits uses later minus earlier. Each row also shows both top-1 credits. A higher loss can occur while the winner stays the same. Expand **Acquisition work and revisions** for the active rules, candidates and scans from public model information. Times cover one evaluation. Sizes cover the named file and companion packs using filesystem metadata. They cannot isolate incremental revision costs. These are separate fits on a previously examined panel. Training time, direct knowledge reuse, causal interference and longitudinal forgetting remain open measurements.

![Three public evaluations and target comparisons](workbench-foundation/wave-curves.jpg)

## Follow case 133

From the curves choose **Case 133**, or choose **Learning Inspector → Investigate case 133**. This is a preselected within-model diagnostic on c285c171, independent of the selected scale pair. It uses the [qualified prompt digest and byte range](../scripts/qualify/case133/identity.json). It does not tokenize a story in Swift.

The stage leaders are all “of”. Confidence falls from 77.36% to 60.08% to 45.06%. Select D103 and open the admitted witness in **Graph**. The historical target is “that” at story 7460, line 6, slot 43. The ordered uses link prompt slots 93, 92 and 91 to slots 42, 41 and 40. The public evidence identifies the occurrences. It does not return the full training story.

**Test current prompt** runs the same intervention for an eligible model and prompt. A closed head is copied with its packs to temporary storage. Only Runtime opens it and publishes revisions. The joint rule and dependent extension are withdrawn together. The probability of “of” rises to 77.36% with 1,327 matches. Restoring both returns 45.06% and all 1,458 matches. The app checks exact serialized output including all 1,593 masses, stages and ordered witnesses, excluding only the deliberately new revision pin. The original model stays untouched. This does not isolate the effect of removing one occurrence. The app refuses to certify an incomplete page beyond 2,048 matches.

![Learning Inspector running case 133](workbench-foundation/wave-inspector.jpg)

[Source slots in Graph](workbench-foundation/wave-source.jpg) · [Foundation/2 reference](../scripts/qualify/case133/foundation2.json)

## Reproduce the review

Build with the [normal instructions](workbench.md) using the matching public Runtime worker. Set `QLM_REVIEW=1` for the isolated review bundle. The base worker also passes the synthetic checks, with the three additional suites unavailable. In the commands below, STAGE is the builder output directory, FIXTURES holds Models and Corpus, and the original closed checkpoints must have their companion files. The extended checks use Models/{100,1000,10000}.db and Corpus/held. Keep the corpus and models outside source control.

```sh
bin="$STAGE/QLM Workbench.app/Contents"
codesign --verify --deep --strict "$STAGE/QLM Workbench.app"
perl -e 'alarm 900; exec @ARGV' "$STAGE/checks" "$bin/MacOS/qlm" "$(mktemp -d)" "$bin/Resources" "$FIXTURES"
perl -e 'alarm 240; exec @ARGV' env QLM_NATIVE_CLI="$bin/MacOS/qlm" python3 -B apps/workbench/notebooks/check.py
```

The packaged checks replay a selected case for each advertised suite and scale. Runtime independently reproduced the exact nine reports, three scorecards and case 133 outputs. Manual checks covered all four protocols, saved report replay, inspection, the graph jump and temporary Chat → word five → Playground. The three original defects have tests for prompt-only and mixed origins, stale displays and refusal of nonmatching identities. The synthetic admission control returned 153 matches, 152 admitted and one excluded.

## Remaining public requirements

Runtime and Foundation own future task protocols, exact prompt retrieval from arbitrary target coordinates, individual-use interventions, acquisition timing and reuse identity. Workbench owns navigation, controls and display. The next restoration wave covers SVAMP, bAbI, LAMBADA, PrOntoQA and ARC-Easy. Each needs an identified split, a versioned score, coverage, a positive control and a replayable example before it can be counted as executable.
