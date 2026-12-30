> Historical assessment from the preview programme. See the [current Workbench guide](../../workbench.md) for supported commands.

# QLM Workbench feature parity and benchmark inventory

30 December 2026 · Baseline `aac28890`. [Evidence receipt](workbench-evidence.json)
records SHA-256 identities, split metadata, sample checks and results. Sources
are local unless linked. Preserve the immutable archives outside the engine.
Do not copy sealed items into the app. No historical scoring code runs in a
new model session.

**Follow-up audit.** See the [interactive product audit](workbench-product-audit.md)
for the reconstructed applications and exact limits of the tests. The
historical source inventory below predates the research integration.

## Versions and evidence

“Runner” means an implementation exists for the named version. It does not
promise its old files still load. “Report” means presentation or import.
“Unknown” means evidence is missing. A shared version string cannot establish
feature parity. Bundles and archives are identified separately below.

| Build or line | Playground and Graph | Suites and Milestones | Scores, Transfer, Curves, Efficiency, History | Evidence and present constraint |
|---|---|---|---|---|
| Local saved runs, unversioned | Recorded traces | Apple stories ran | Saved case results | Two 22-case runs survive. No reliable build number. |
| 0.7 build 12 | Python bridge in bundle | Stories, CAP and LT runner in bench.py | Opened suite browser via New Experiment after history refusal | /Applications/.qlm-build13.4G9w6l/previous, archived without .app extension. |
| 0.7 build 13 | Adds Models.json | Same bench.py digest as 12 | Opened the comparison picker. No compatible baseline for the selected LT run | /Applications/.qlm-build14.KkD8Fx/previous. The parent folder names the installer, not the retained build. |
| 0.7 build 14 | Chat, Replay on Another Model, compare, Playground graph/attention/decisions, editing | Benchmarks.swift has 22 choices. Worker routes LT, Stories and CAP. | RunArchive.swift and RunHistory.swift save cases, compare compatible runs, reopen snapshots | Recovered source in Q/worktree-salvage-2026-12-21/qlm-workbench/untracked.tgz. Info.plist says 14. The owner's December account includes milestones. This snapshot does not establish that build 14 shipped those panels. Reconstructed from the salvage. Experimental B2Y reran CAP canonical and LT-94. The original installed binary was not found. |
| Review 0.7 build 15 | Chat, Inspect, Compare, Playground, model selector, WRRU diagnostic | Suites with unrestricted/choice/phrase. Milestones has synthetic controls and local dev TSV | Scores, Transfer, Curves, Efficiency, Graph and History are real report views. 0/8 qualified QLM Table 5 results. | Interactively opened the installed app, selected Choice and visited the seven milestone panels. Saw a missing archived Python extension error for the old engine. A later test of B2Y experimental ran 31 synthetic control items. |
| Native 0.8 build 15, [PR 279](https://github.com/chrishayuk/qlm/pull/279) = `49ae5ba7` | One-token native prediction, supporting paths, remove, return to saved frame, explicit END | Run prefixes, 1–128 independent lines, 4,096 bytes each. Shows IDs, probabilities and first END count over completed trials. | Session diagnostic only, no accuracy without labels. | Inspected merge diff, NativeRead.swift, NativeChecks.swift, Workbench.swift and guide. Returning to a frame does not prove inverse execution. |
| Native development `bb23bd4d`, `4af6d5ae`, `b5b234c5`, `ad1cdfe1` | Per-token reads, sampling, then HTTP Chat | Single-token preview removed in ad1cdfe1 | No evidence of historical suite restoration | Source history. Preserve the batch experience separately. |
| workbench-v0.1.0 `20b3cbdd` | Served Chat, RPC Models, local sampling and reads | No scored benchmark UI | Notebook chat export, single profile | Source. Historical benchmarking and multi-model comparison explicitly suspended. |
| workbench-v0.2.0 `a6a31d0a`, installed build 17 and baseline | Token inspection in Chat and Models. Loaded del4-native-1, generated 10 IDs including END from “Once upon a time”, inspected five alternatives and Reads. Session replay matched. | No historical suite scoring | Saved chats. Prefix replay differs from live continuation. | Interactive plus Swift tests. Tracked app tree unchanged at baseline. Old pin cannot discover a revision file. Chat frame lost four links in the test. |
| Experiments edition `77fce989` | Separate pins, new-word reads without per-word amounts | Source includes independent prefix diagnostic | Isolated settings and history | Source only, unmerged engine. No evidence of full historical runners. |
| Archived DEL4 preview | CLI observe, generate, reset, graph, why, top and probability | No suite UI established | Live session, no disk history | Q/worktree-salvage-2026-12-21/qlm-del4-preview. Some reads could lock state. |

Here **Q** means the sibling qlm-archive directory, **E** its experiments
directory and **D** E/delivery-2026-12-12. **Review** means the installed
QLM Workbench Review.app/Contents/Resources in the user's Applications.
Build 14 sources are under workbench/ inside the tar. The delivery tag
`bca9a827` alone omits that untracked source.

Related tools reviewed separately in [the tooling review](workbench-review.md).
Knotrail Learning Lab displayed Zero position 1957 acquired at R8 and lost
at R9. In Interference Explorer, proposal 2 at address 496 showed 26 gains
and 61 losses on training replay. Those are different populations. LARQL
Operation Studio and Diamond were source/recording reviews only. Browser
automation was unavailable. The later audit rebuilt build 14 and PR 279 privately without installing either.

## Restoration tests

| Experience | Best surviving implementation | Acceptance on the new public API |
|---|---|---|
| Unrestricted prediction, raw gold probability, ranked alternatives | Stable RunRow, Worker, Review/native_lt.py | Rust chooses the ID. Display raw mass, rank, coverage and OTHER separately. Absent gold is unavailable unless the engine specifies its mass. |
| Choice, ties and abstention | LT scorer, Review diagnostic.py and NativeChecks | Request constrained outcome from Rust. Never present the top visible label as a choice or END as intentional abstention. Keep the original row. |
| Greedy, sampling, step, history | Stable LocalPlayground, TurnReads, session replay | Save budgets, temperature, top cutoff and draws. Inspect every generated position using native evidence. Mark prefix replay. Preserve generated origins across continuation only when supported. |
| Batch and comparisons | PR 279, 0.7 Compare and RunHistory | Preserve duplicates and order. Keep two or more pinned runs. Select regression, open the original prediction, then its uses. Include misses, unavailable, stopped and unrepresentable cases. |
| Graph and notebook | Operation Studio, 0.7 Playground, Stable link removal | Separate editable links from contributing uses. Compare original, withdrawal, unrelated control and undo, including uncertainty, replay and retained history. |
| Training and learning curves | Baseline CLI ledger and fit progress, 0.7 imported curves | Expose failed and successful attempts, objective units, train/validation losses, vocabulary and reuse, prequential savings, cost per improvement and checkpoint sequence. Never invent validation from training. |
| Learning history | Zero Learning Lab | Compare each successive checkpoint and endpoints. Retain unchanged controls, newly gained, lost and recovered cases. Explain changed computations only from pinned evidence. |

## Measured suites and historical definitions

**0.7 suite picker.** See build 14 BENCHMARKS.md, Benchmarks.swift, bench.py,
bridge.py, stories.json and Review/native_lt.py. Only the four collections
below and their slices have evidence of suite integration. CAP totals overlap.

* **Lily & Tom Relations.** E/LT-BENCH/SPEC.md and scorer-v0.2/lt_scorer_v02.py.
  LT-001–082 scored. 083–084 judged generation and 085–094 graph interventions
  excluded. v0 credited a key anywhere in four words. v0.2 requires the first
  non-stop word of up to eight greedy words to match the answer key. Choice
  requires the unique highest next-sentence likelihood among representable
  prompt content, names, yes/no/unknown and key. Missing key counts wrong.
  Keep paired cases, name swaps and first/last biases. Phrase v1 additionally
  tests the entire normalised prefix with digit and alternative handling.
  The Apple stories are a different suite.
* **Apple stories.** 22 checks, last four sharing context. DEL3-B2 and
  DEL4-base-3 both scored 4/22 in the saved local runs. Compare per case.
* **CAP canonical.** Three next-ID checks, two overlapping development.
* **CAP development.** 845 rows, first generated ID against Workbench encoding.
  The 18 slices are rep, rare, dist0/4/12/24, compete, names, distractor_girl,
  distractor_boy, 009_clues, 010_binding, 011_transfer1/2/3, 011_move,
  012_twohop and 014_longrange. Do not add slice counts to the collection.

**Recovered results.** Six records in Application Support/QLM Workbench/Benchmark
Runs/v1, 372/372 compressed trace hashes matched. DEL4-base-3 LT run 966B274A
had 6/82 unrestricted, 18/82 choice and 3/82 phrase. Three WRRU-004-D runs
each had 0/82, 12/82 and 0/82. In FEF6EE00 the saved first frame was END
77/82 times. Separate adapter/scorer digests 4f54b5c7, a526d2fa and 632716f6
prevent an automatic paired claim, even with dataset 3b29369b. Identical
repeats do not increase sample size. WRRU is a model under test, not a suite.

**QLM-CAP design.** E/qlm-cap-design-2026-12-10/SPEC.md is a proposal.
001 lexical relatedness, 002 nonce learning (Wug), 003 utilisation in unseen
frames, 004 Bat/Play disambiguation, 005 John identity, 006 name recall
(Lily/Mia), 007 predecessor addressing, 008 Snake induction, 009 combined
clues, 010 binding, 011 state updates, 012 multi-hop inference, 013 structural
paraphrase, 014 long-range facts and 015 story composition. Important is an
owner-recalled probe without a verified mapping here. Preserve incremental
and in-context conditions separately.

**CAP v1 development** is a third population. D/capq/CONTRACT.md, gen.py and
dev.jsonl define 200 matched pairs per family. D/del3/native/b2pre/cap_native.py
scores the observed prompt against all IDs and against the supplied candidates.
The archived b2pre-cap.log percentages below were carried into the B2 scorecard.
No confirmation claim. Never consume these examples for training.

| Family | Top 1 % | Choice % |
|---|---:|---:|
| 006 name | 3.25 | 61.50 |
| 007 address | 51.75 | 77.75 |
| 008 copy | 45.00 | 61.50 |
| 010 binding | 33.75 | 59.50 |
| 010P possessive | 36.75 | 64.00 |
| 011 replacement | 51.00 | 54.50 |
| 012 two steps | 41.25 | 78.50 |
| 014 long range | 24.25 | 77.25 |

## Wider evaluation infrastructure

These are external historical runs. No evidence they were buttons in 0.7.
D/del3/b2-bench/SCORECARD-DEL3-B2.md, results/full/DEL3-B2 and b2_backend.py
are the reference. See [suite](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/benchmarks/suites/v0.1.json), [tasks](https://github.com/chrishayuk/qlm/blob/legacy/qlm-final/benchmarks/tasks)
and the evidence receipt for pinned revisions, metrics, counts and fingerprints.
Seven present sample files matched their recorded hashes. The other two
results have no corresponding local sample file in that folder.

| Dataset and reduction | DEL3-B2 | DEL1 | GPT-2 124M | Qwen3 0.6B Base |
|---|---:|---:|---:|---:|
| TinyStories 430 stories, 85,404 known positions | 3.5805 bits/word, perplexity 11.96 | — | — | — |
| TinyStories rolling validation, 21,990 stories including openings | word perplexity 22.79, 0.881 bits/byte | — | — | — |
| Arithmetic 10 subtasks × 2,000, mean accuracy % | 90.32 | 90.32 | 0.27 | 87.41 |
| SVAMP test, five-shot numeric exact %, 300 | 17.33 | 17.00 | 5.33 | 46.00 |
| bAbI generated exact match %, 20,000 | 34.95 | 37.36 | — | — |
| PrOntoQA validation, true/false likelihood %, 500 | 51.60 | 51.60 | 52.20 | 49.00 |
| CLUTRR test2to10, 18 relations by likelihood %, 1,048 | 5.82 | 5.44 | 13.36 | 16.03 |
| LAMBADA OpenAI test, continuation accuracy %, 5,153 | 8.40 | 4.70 | 32.56 | 54.32 |
| ARC-Easy test, unnormalised accuracy %, 2,376 | 26.05 | 26.73 | 43.81 | 65.32 |
| GSM8K flexible exact %, 1,319 | 1.36 | 1.29 | — | — |

The table transcribes the historical card. Check exact protocol identity
before a new comparison. B2 uses supplied arithmetic. Native 12-token
first-line arithmetic 90.20% on 2,000 and SVAMP 15.67% are separate.
Keep SVAMP sign handling versioned. ARC normalised 24.83%, GSM8K strict 0%,
LAMBADA perplexity 1,374, bAbI every-fifth 37.95%, babi25 and forced-location
probes have distinct meanings. Record unknown-word mapping and whitespace
denominators. B2Y is a distinct model. Its archived comparison manifest is
E/DEL4/DEL4-native-1-evaluation/pins.json.

**COMPOSE.** E/mid-compose-001-2026-12-12/RESULT.md records standalone
composition from 400 expressions, including 100% on the ten arithmetic
types. MID-COMPOSE-002's RESULT.md reports 8 wrong among 8,800 well-formed,
but missed the unseen-notation gate. These historical research programs
cannot supply model behaviour. Re-evaluate via public acquired uses.

## Transfer and registration

Review/registry/milestones.json, diagnostic-controls.json, qlm_bench/diagnostic.py
and milestones.py distinguish synthetic and local TSV label-likelihood tests
from imported qualified fine-tuning reports. The eight controls contain
31 examples plus a separate four-item Binding probe. WRRU permits only
Binding. No qualified QLM reports were bundled. Scores below are historical
GPT-1 references in points from the registry, not synthetic measurements.

| Task | Metric | Scratch | Pretrained |
|---|---|---:|---:|
| CoLA | MCC | 18.9 | 45.4 |
| SST-2 | accuracy | 84 | 91.3 |
| MRPC | F1 | 79.4 | 82.3 |
| STS-B | Pearson | 30.9 | 82 |
| QQP | F1 | 65.5 | 70.3 |
| MNLI | accuracy | 75.7 | 81.8 |
| QNLI | accuracy | 71.2 | 88.1 |
| RTE | accuracy | 53.8 | 56 |
| Published eight-task mean | distinct from GLUE composite | 59.9 | 74.7 |

Story Cloze occurs in E/POPULATIONS.md as overlap protection. RACE is
reserved in D/clean/ACCEPTANCE.md. No verified full runner or score was
located here for Story Cloze, RACE Middle or High, SNLI, SciTail or separate
MNLI matched and mismatched splits. Recover split, licence, exact task
definition and matching scorer before enabling each. GPT-2 2019, GPT-3
2020, 2017 and Modern are plans in the milestone registry. MBPP is listed
without an enabled execution protocol. The target registry is not a run log.

## Comparability gate

Pin dataset revision, ordered case IDs and prompts, segmentation, split,
scorer and adapter versions, metric, budget, shots, origin, sampling and
coverage. Compare models only when those conditions match. Keep model and
engine identities visible. Record time, peak RSS, storage, hardware, thread
count and cold/warm state separately from accuracy. Unknown measurements
remain empty. Keep historical findings readable while matched reruns await
the [public integration milestones](workbench-integration.md).
