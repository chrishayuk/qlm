# Workbench Wave 2 · review

The Workbench changes build on Runtime 3b556e85 and the combined Wave 1 stack 6e7e033c. All QLM operations use public CLI or RPC. The [Runtime contract](runtime-wave2.md) and [readiness register](workbench-readiness.md) distinguish protocol versions. The [acceptance register](workbench-acceptance.md) tracks 72 capabilities.

## Run the review locally

Use the [macOS build instructions](workbench.md). Set `QLM_REVIEW=1` when running the builder to isolate the application identifier and storage in QLM Workbench Wave 2. The synthetic checks run without external data. For the research review keep these local folders beside the app, outside source control.

- **Models** contains the original 100.db, 1000.db, 10000.db and companion packs for the Wave 1 pins.
- **Corpus/held** is the [original validation 100–199 file](benchmarks.md) with NUL separators.
- **Suites** holds the five original JSONL files from the [manifest](../benchmarks/wave2/prefix.json). If absent, use **Locate dataset**. Workbench and Runtime check the file fingerprints.

The extended checks use the directory containing those folders as FIXTURES. STAGE is the directory the builder creates. Use a new output directory for each run.

```sh
bin="$STAGE/QLM Workbench.app/Contents"
codesign --verify --deep --strict "$STAGE/QLM Workbench.app"
perl -e 'alarm 900; exec @ARGV' "$STAGE/checks" "$bin/MacOS/qlm" "$(mktemp -d)" "$bin/Resources" "$FIXTURES"
python3 -B apps/workbench/readiness.py "$bin/MacOS/qlm"
```

## Interpret benchmark results

**Evaluation → Benchmark catalogue** lists 131 definitions. The five additions measure greedy answer prefixes on December 21 prompts. They use separate identifiers from the archived tasks. All five recorded zero hits at 100, 1,000 and 10,000 stories. The same vocabulary applied at all three scales.

| Diagnostic | Cases | All gold forms available | Within draw budget |
|---|---:|---:|---:|
| SVAMP | 300 | 0 | 0 |
| bAbI | 300 | 122 | 122 |
| LAMBADA | 600 | 65 | 65 |
| PrOntoQA | 500 | 0 | 0 |
| ARC-Easy | 400 | 10 | 10 |

Select **Run suite**, filter by reason and select **Inspect**. **Compare runs** re-executes the same suite on a compatible baseline and asks Runtime to pair both complete reports. **Both rows** checks both prediction pins. A first-row change can coexist with an unchanged verdict. **B2Y archive** displays 17 historical references with population, checkpoint and harness identities. The December 21 arithmetic reference of 0.9030 comes from a different scoring protocol. It does not establish a matched decline on the new model.

Absent gold, unknown stops, other output and unscored cases have different meanings. Lily & Tom tests key presence, CAP skips absent gold and exact arithmetic counts it as a miss. Vocabulary support and a sufficient draw budget establish prerequisites. Neither establishes acquisition or selection. Unsupported candidate choice, actual reuse and pre-read reference selection need additional evidence.

## Inspect change

In **Learning curves** compare the three checkpoints and select **Inspect** on any paired target. Runtime supplies the exact context, surface, bucket and score from the original report. The app checks both first rows against live prediction. For 100 → 10,000, story 199 line 70 slot 22 lost confidence in “And” (2.9923 → 14.9666 bits). Switching to improvements revealed story 140 line 2 slot 27 “place.” (15.9710 → 0.1926 bits, full credit gained).

**Learning Inspector** also accepts any Playground prompt with compatible checkpoints. For same-repository revisions, **Match evidence** compares uses for the selected outcome. Truncation makes matching unavailable. Equal historical coordinates cannot prove retained knowledge. Joint withdrawal still includes dependent computations. Individual-use withdrawal is unavailable.

**Acquisition work and revisions** shows 22.0324 and 1.3938 net held bits saved per extra training story over the two successive scale intervals. The three fits are separate. Repository sizes include all revisions and packs.

## Evidence

The signed review exercised 24 suite reports, 16 matched suite pairs, three matched TinyStories pairs and the original case 133 restoration. Runtime independently compared all 15 external reports with the CLI. The extended checks also verify a known regression, an unknown improvement and mismatched input rejection. Preserve test outputs locally because reports contain prompts and answers.
