# Runtime and Workbench restoration backlog

The 51 original groups below keep their audit IDs, earlier status, ownership and acceptance criteria. They describe Research `3bc18f0a`, the study at `f776fe74` and the [historical product](https://github.com/chrishayuk/qlm/tree/legacy/qlm-final). The separate [72-item Workbench register](workbench/workbench-acceptance.md) uses different groupings. Do not add the two totals.

The first audit found 6 supported, 16 partial, 22 missing, 2 retired and 5 incompatible groups. An intermediate preview moved 01–03 from missing to partial. Those counts are historical. On the consolidated client, check the current scope below before interpreting an older status.

## Integration evidence and remaining work

F means Foundation, R means Runtime and W means Workbench. Archive A14 is the recovered 0.7 build 14. R15 is the Review 0.7 build 15. N15 is the native 0.8 snapshot at `49ae5ba7`. Stable denotes build 17. [Workbench evidence](workbench/workbench-parity.md) identifies the original sources.

| IDs | Current coverage | Remaining acceptance work |
|---|---|---|
| 01–04 | [Complete text and Chat](../workbench.md) select literal input or prior turns. [Native checks](../../apps/workbench/Foundation/Checks.swift) exercise distinct pins, an empty history, a second turn and saved replay. | W/R, qualify all historical management actions and full-thread replay against another revision. No instruction-following behavior is assumed. |
| 05–08 | Explicit open, verified pins and public distribution reads. Prompt and historical witnesses have distinct scopes. | W/R, test pack relocation, library conflicts, stale results after failed reads and complete export. Keep 07 retired. |
| 09–13 | [Prediction and generation](../inference.md) expose ordered IDs, greedy or seeded draws and unknown stops. | F/R/W, test batch ordering, raw lexical support, constrained choice and representability. Keep incompatible END and spelling contracts separate. |
| 14–17 | [Training](../training.md) accepts complete blocks and reopens the parent across append. A synthetic lesson exercises the lifecycle. | F/R/W, track population, duration, memory and failure costs over continued learning. The old 80-story minimum and component fit plans do not apply. |
| 18–21 | Three [notebooks](../workbench.md), saved turn replay, position comparisons and [directed witnesses](../inspection.md) are available. | R/W, restore archival provenance and drill-down without executing imported actions. Pin every displayed result. |
| 22–24 | [Case 133](../../scripts/qualify/case133/README.md) reproduces joint withdrawal and restoration. [Observation capture](../telemetry.md) separates clocks, work and evidence. | F/R/W, qualify selective use edits, controls, operation costs and recovery. Component-only diagnostics stay archived. |
| 25–28 | The ordinary wheel uses the public Rust facade. [Conformance](../../python/tests/conformance.py) checks CLI, RPC, HTTP and Python. Cancellation applies to active RPC reads. | R, preserve explicit limits and verify new routes on identical results. No component loaders or independent sampling. Keep 28 retired. |
| 29–51 | The [catalogue](../cli.md) advertised one executable scorer, `foundation.next.v1`, at the time of this audit. See [current coverage](../roadmap.md) for the nine runnable protocols. Group 35 retains an executable [fixed panel regression](../benchmarks.md) with its own identity. Historical TS-001 and B2Y remain separate. | F/R/W, retain each original definition, population, coverage, scorer and reason for refusal. Require a matched protocol and executable test before offering Run. Group 51 recovered seven sets of saved outputs, without a new native scorer. |

## Reading the historical tables

These labels preserve the original findings. Supported applied to a particular tested surface, partial to incomplete coverage, and missing to unavailable workflows. Retired paths stay out of current execution. Incompatible semantics require a separate protocol. References to old study sessions, compact files and explicit base execution describe former implementations only.

## Product parity

| Capability and evidence | Status | Retained behaviour and restoration test | Owner |
|---|---|---|---|
| **01** Multi-turn chat, A14 turn and Stable ServedChat | Missing | Research prediction is a prompt. Specify role framing, separators, generated origin, stop and incremental session semantics. Replay an entire transcript cold. | F/R/W |
| **02** New, temporary, rename, duplicate, delete, copy and select chat text, A14 Workbench and Stable History | Missing | Retain local histories read-only. Test temporary chat leaves no record and saved chat reopens with the original model pin. | W |
| **03** Replay on another model, A14 history and compare | Missing | Keep identical inputs and distinguish replaying recorded tokens from generating new continuations. | W/R |
| **04** Model selection and switching, A14 profiles and Stable checkpoints | Partial | Research selects verified pins. Exercise two open pins, changing models mid-draft, old origin labels, error and return. | W/R |
| **05** Discovery, reopen and validation | Supported | Research discovers incremental checkpoints and refuses pin mismatch. Compact schema uses explicit CLI selection and packs. | R/W |
| **06** Import from folder, export, rename, move, delete, whole history | Partial | Explicit open exists. Require verified pack list, revision enumeration, copy to new folder, cold validation and safe conflict handling. No general exporter established in the older app. | F/R/W |
| **07** Manifest crawling and Python engine bridge | Retired | Keep historical bundles isolated. Discover by public verified metadata. Never inspect arrays or rebuild a graph in Swift. | R/W |
| **08** One-step full prediction, N15 and Stable | Supported | Prompt, selected outcome, distribution and witness pages verified on the study. Compare all masses and report origin. | F/R/W |
| **09** Raw lexical gold, restricted choice, tie and abstention, A14 and R15 | Partial | Position reports supply bucketed loss and tie credit. Constrained choice needs a Foundation decision, exact gold support and unrepresentable state. | F/R |
| **10** Unlabelled prefix batch, N15 | Missing | Restore 1–128 independent nonblank lines, 4,096 bytes each, duplicates and ordered results. Preserve END count only on models with END. | R/W |
| **11** Seeded generation and stopping | Supported | Study returns up to 32 steps, emitted IDs, probabilities, seed, unknown or limit. Replay exactly. | F/R/W |
| **12** Greedy, temperature, cutoff, sample draws and single step, Stable Playground | Partial | Baseline sampling and study seed differ. Negotiate supported controls and reject the rest, with no client token choice. | F/R/W |
| **13** Sentence END, spell and OTHER semantics | Incompatible | Unknown at zero is a pooled bucket. No END or productive spelling in the study. Never relabel unknown as EOS. | F |
| **14** Baseline text acquisition, fit and training source picker | Partial | Baseline supports selected text. Study accepts bounded intact stories under specific schedules. Show exact split, source digest and supported schedule. | F/R/W |
| **15** Continue learning and compare revisions | Supported | 80+20, direct 100, 100+20, reopening parent after append. Compact scale has no append. | F/R/W |
| **16** Fit plans, recount, reuse, clause and selected reads, CLI | Incompatible | Retain on supported original engines only. New model fit choices belong to the library. | F/R |
| **17** Study training curve, larger corpus and cost | Partial | Compact CLI fits 100, 1k and 10k. Research StudyJob has a 100-document and 100,000-byte input contract. Add explicit schema selection and measured cost curves. | R/W |
| **18** Experiment action lists and .qlmwork import/export, A14 | Partial | Research snapshots can open and replay. Import prior actions as provenance with unknown fields visible. Never auto-run embedded actions. | W/R |
| **19** Durable benchmark traces, A14 RunArchive, scores and coverage changes | Partial | Workbench recovered six runs and checked 372 trace hashes. Preserve unreadable and unavailable states, adapter digests and original case order. | W |
| **20** Side-by-side model/checkpoint comparison | Partial | Paired study panels work. Add general ordered run pairing with coverage, misses, counterfactual effects and regression drill-down. | R/W |
| **21** Graph, explanations and reads, Stable ServedChat and Playground | Partial | Stable served chat emits empty edges. Current study supplies references and paged witnesses. Display only emitted edges and distinguish equal-valued occurrences. | F/R/W |
| **22** Attention, nearest neighbours, slot state, trace and numeric stages, Python and A14 | Incompatible | Component diagnostics remain explicit for their original engines. A graph learner needs its own actual computational references. | F/R |
| **23** Manual link edits and undo | Partial | Baseline remove/restore and unaffected control passed. Joint standing toggles the entire selected computation. Individual-use withdrawal requires new stable targets. | F/R/W |
| **24** Timing, memory, storage, budget and cancellation | Partial | CLI wall time, peak RSS, storage, staged events and SIGINT exist. Preserve attempts, queue cost, lifetime vs stage peaks and warm/cold identity. | R/W |
| **25** Native Python load, run, predict, sessions, diagnostics, graph and learn | Partial | Default prediction runs the full model. Explicit predict_base and legacy bindings remain. No general Foundation training or intervention binding yet. | R |
| **26** Rust, CLI, JSON-RPC and HTTP execution | Supported | Native model.run/HTTP run, CLI and embedded results are compared against the same runner. Model-bound session, invocation and intervention support remains capability-specific. | R |
| **27** OpenAI-style single-turn text, loopback, framing | Partial | Compatible model routes remain. Study lacks compatible finish semantics. Framing completed text is distinct from incremental token streaming. | R/F |
| **28** Old component paths masquerading as complete execution | Retired | Preserve historical measurements at their explicit scope. Test the full distribution before accepting a default interface. | R |

## Suite-by-suite restoration

All rows below require pinned corpus, split, sample order, adapter, scorer, model, budgets and original coverage. For missing runs **R** owns public invocation and the retained record, **W** the view and **F** any missing model operation. Do not reinterpret benchmark subsets as independent experiments.

| Historical definition | Status | Restore or preserve |
|---|---|---|
| **29** Apple Stories, A14 bench.py | Missing | 22 labelled answers, four with shared history. Preserve Observe, Continue, Question and final normalisation. |
| **30** Lily & Tom 94, A14 run_lt and R15 native_lt | Partial | Imported evidence. Preserve 82 ordinary rows, two judged generation items and ten interventions, unrestricted, candidate choice with ties, phrase v1 and unrepresentable counts. The historical word-mass remap is protocol specific. Missing pinned extension blocks the older DEL4-base-3 arm. |
| **31** CAP canonical, A14 | Missing | Three first-generated-ID tests, two overlapping development. |
| **32** CAP development, A14 | Missing | 845 rows, 18 slices and original rank calculation. Retain coverage when gold has no ID. |
| **33** CAP v1 development, external cap_native.py | Missing | Eight paired families, 200 pairs each, unrestricted and choice. Separate from CAP development. |
| **34** Proposed QLM-CAP 001–015 | Missing | Preserve the design registry. No assumption of a complete runner for all proposals. |
| **35** TinyStories frozen TS-001 and scale | Supported | Permanent 60-story vocabulary regression, matched positional credit, bucketed perplexity and held-out revision comparison. Scale currently via CLI. |
| **36** TinyStories growing vocabulary | Missing | Separate protocol, explicit lexical support and common-unit score. F supplies the model and lexical probabilities. |
| **37** TinyStories rolling and 430-story known-word benchmark | Incompatible | Preserve openings, original word/byte units and OOV policy. Bucketed loss cannot replace either. |
| **38** Exact arithmetic | Missing | Preserve ten subtasks, 2,000 each and macro reduction. Separate the first-line 12-token trial. Do not add application arithmetic to QLM. |
| **39** SVAMP | Missing | Five-shot numeric exact, sign and extraction version, test 300. Preserve separate native protocol. |
| **40** GSM8K | Missing | Keep strict and flexible answer extraction and original shots distinct. |
| **41** bAbI | Missing | Full generated answers, every-fifth slice, babi25 and where-1/2/3 forced-choice controls each have distinct IDs. |
| **42** PrOntoQA | Missing | True/false likelihood, validation 500. |
| **43** CLUTRR | Missing | 18 candidate relations, test2to10, original context and answer likelihood. |
| **44** ARC-Easy | Missing | Preserve raw and length-normalised candidate accuracy as separate metrics. |
| **45** LAMBADA OpenAI | Missing | Continuation accuracy and perplexity have distinct denominators. |
| **46** MBPP | Missing | Listed, no qualified execution in v0.1. Do not run generated code as part of this adapter. |
| **47** GLUE-style diagnostics, R15 | Missing | CoLA MCC, SST-2 accuracy, MRPC F1, STS-B Pearson, QQP F1, MNLI, QNLI and RTE accuracy. Restore synthetic 31, separate Binding four and labelled local TSV workflows. |
| **48** Transfer, curves, efficiency and published comparisons, R15 | Missing | Restore registry-backed reports and imported records. Eight-task published reference is distinct from a GLUE composite. No bundled qualified QLM Table 5 result. |
| **49** Generation quality, historical B2Y and comparative research | Partial | Seeded samples work. Preserve blind ratings, ordering, judges and guard metrics with identity. No judge feeds inference. |
| **50** B2Y CONFIRM-3, composed F1, block/story, COMPOSE | Incompatible | Use the B2Y archive for its original protocol. F1 has matched records. Keep standalone research programs and component scopes separate. |
| **51** Story Cloze, RACE, SNLI, SciTail, separate MNLI splits | Missing | Original audit missed the December 21 internal splits. The dec21 catalogue binds all seven to their measured populations and outputs. Preserve subset and licence restrictions. |
