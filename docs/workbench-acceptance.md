# Workbench acceptance · Foundation/2 with Wave 2

30 December 2026 · Runtime 3b556e85 on the combined Wave 1 stack and this Workbench branch.

**8 restored · 39 partial · 13 missing · 8 improved · 1 retained · 2 superseded · 1 retired · 0 broken**

The [original audit](archive/workbench/workbench-product-audit.md) and [Research register](archive/workbench/workbench-acceptance.md) retain their original scope. This is a fresh assessment. The third status column applies to the locally signed combined review app. The [Wave 1 snapshot](workbench-acceptance-wave1.md) preserves the intermediate statuses. Rows 35 and 70 advanced. The five new prefix diagnostics remain partial under the historical task criteria.

Retained, restored and improved describe scoped working behaviour. Partial can include historical scores alone, always identified below. A definition alone receives no execution credit. Missing includes proposals. No new retirement is proposed. Superseding the old TinyStories execution path preserves the original as an archived scientific reference. It does not make its scores equivalent.

All three originally broken rows have permanent Swift checks in [Checks.swift](../apps/workbench/Foundation/Checks.swift). The package builder runs these with a synthetic lesson. Runtime separately built the same Swift sources, verified scope, state and mismatch checks and matched the 15 external suite reports against the public CLI. See [review evidence](workbench-wave2.md) for the extended run.

| ID | Capability | Initial | Research | Foundation/2 | Evidence or open work |
|---|---|---|---|---|---|
| 01 | Conversation and composer | Missing | Restored | Restored | Default workspace with raw completion and Chat modes. |
| 02 | Multi-turn context | Missing | Restored | Restored | Transcript receipt tested on a different revision in turn two. |
| 03 | Conversation sidebar | Missing | Partial | Partial | Search and pin present. Date grouping missing. |
| 04 | New and switch chat | Missing | Restored | Restored | New thread, draft switching and saved selection. |
| 05 | Rename, pin, duplicate, archive | Missing | Partial | Partial | Rename, pin and duplicate available. Archive missing. |
| 06 | Delete and recovery | Missing | Partial | Partial | Confirmed move to Trash available. Recovery untested. |
| 07 | Temporary conversation | Missing | Partial | Restored | Generated on 10k and inspected word five with saving disabled. Ending restored the prior thread. |
| 08 | Search and commands | Missing | Partial | Partial | Search works across titles and messages. Command palette missing. |
| 09 | Copy answer or conversation | Missing | Partial | Partial | Copy actions present. Clipboard round trip unverified. |
| 10 | Export one chat or notebook | Missing | Restored | Partial | Conversation file round trip tested. Native experiment exchange is incomplete. |
| 11 | Read old conversations | Missing | Missing | Missing | Archived transcripts remain with their historical application. |
| 12 | Conversation replay and fork | Missing | Restored | Restored | Receipt verification and branching through a chosen turn. |
| 13 | Checkpoint selection | Improved | Improved | Improved | Public pin validation and reopening, with adjacent sample discovery. |
| 14 | Engine configuration | Missing | Missing | Missing | No user interface for selecting or configuring a worker. |
| 15 | Model switching inside a chat | Missing | Restored | Restored | Model selected per request and earlier receipts retain their revision. |
| 16 | Menu bar, keyboard and typography | Missing | Partial | Partial | New chat shortcut. Tray and typography preferences outstanding. |
| 17 | Stop and partial replies | Partial | Partial | Partial | Process cancellation supported. No partial streaming. |
| 18 | Settings per reply | Partial | Partial | Partial | Greedy or sampled, seed and budget. No temperature or top-k. |
| 19 | Transcript to graph | Missing | Partial | Partial | Generated step replay works. Input occurrence selection missing. |
| 20 | Unrestricted next word | Retained | Retained | Retained | Unrestricted public next-word distribution. |
| 21 | Ranked alternatives and raw mass | Improved | Improved | Improved | Runtime ranks, raw probabilities and complete response. No local ranking. |
| 22 | Correct-answer probability | Partial | Partial | Partial | Gold mass and rank when provided by suite. No arbitrary gold entry. |
| 23 | Candidate choice, ties and phrase | Missing | Missing | Missing | Historical phrase and choice with ties and END unavailable together. |
| 24 | Generation and seed | Partial | Partial | Partial | Reproducible greedy and seeded continuation, without full sampling controls. |
| 25 | Single-step generation | Partial | Partial | Partial | One draw and per-step replay. No interactive stepping loop. |
| 26 | END, UNK, abstention | Partial | Partial | Partial | Actual unknown or limit displayed. No Foundation END or historical abstention. |
| 27 | Independent batch | Partial | Partial | Partial | Suite prompts run in batches. Independent user prompt lists missing. |
| 28 | Occurrence and step evidence | Partial | Partial | Improved | Verified step, directed source slots and matched versus admitted evidence. |
| 29 | Prompt-local evidence | Broken | Restored | Restored | Prompt-only and mixed pages use scope even for story zero. Nullable location test. |
| 30 | Failure state | Broken | Restored | Restored | Invalidation on bytewise prefix, model, failed lookup and request changes. |
| 31 | Progressive graph inspection | Improved | Improved | Improved | Paged rows plus tracked jump to a specific witness from Inspector. |
| 32 | Visual graph, Attention and Decisions | Partial | Partial | Partial | Stages and directed slots. No free graph layout or complete decision trace. |
| 33 | Relationship removal and undo | Partial | Partial | Partial | Joint and dependents on a copy. No individual occurrence removal. |
| 34 | Intervention notebook | Partial | Partial | Partial | Three replies exported with exact restoration. No independent witness control. |
| 35 | Side-by-side predictions | Improved | Improved | Improved | Two compatible checkpoints on identical prompts, generated prefixes and paired cases. Inspect exact masses, ranks and evidence. |
| 36 | Replay and provenance | Partial | Partial | Partial | Exact turn, observation and suite replay. Intervention export lacks native import. |
| 37 | Discovery by private layout | Superseded | Superseded | Superseded | Supported info and explicit locators replace private discovery. |
| 38 | Legacy engine imports | Retired | Retired | Retired | Inherited clean break. Historical engines remain in their archive only. |
| 39 | TS-001 TinyStories | Improved | Improved | Superseded | Foundation next-word scoring on the same split. Frozen TS-001 remains separate. |
| 40 | Perplexity and bits | Partial | Partial | Improved | Paired bucketed bits and perplexity, visible unknown count and denominator. |
| 41 | Checkpoint comparison validity | Broken | Improved | Improved | Identity mismatch tests and public comparison over all 16,261 coordinates. |
| 42 | Suites and test browser | Missing | Partial | Partial | History replay, matched suites, case filters and failure inspection. Custom suites and task grouping remain open. |
| 43 | Lily & Tom LT-94 | Partial | Partial | Partial | 82 ordinary prompts, content and phrase. No candidate choice, judged cases or interventions. |
| 44 | Lily & Tom Apple stories | Partial | Partial | Missing | 22-case historical story runner absent. |
| 45 | WRRU | Partial | Partial | Missing | Archived comparison only. No current WRRU diagnostic. |
| 46 | CAP canonical | Missing | Missing | Partial | All three run. Zero scorable forms on these models. Original engine semantics remain archived. |
| 47 | CAP development and 18 slices | Missing | Missing | Missing | Development and slices registered only. |
| 48 | CAP v1 paired families | Missing | Missing | Missing | No paired choice runner. |
| 49 | CAP-001 through CAP-015 | Missing | Missing | Missing | Design catalogue only. No unified design runner. |
| 50 | Arithmetic | Partial | Partial | Partial | 1,000 exact greedy cases. Legacy mean and first-line scoring remain separate. |
| 51 | SVAMP | Partial | Partial | Partial | 300 frozen SVAMP greedy prefixes. Numeric extraction and historical scoring remain distinct. |
| 52 | GSM8K | Partial | Partial | Missing | Manifest only. No strict or flexible runner. |
| 53 | bAbI | Partial | Partial | Partial | 300 bAbI greedy prefixes. Full task and restricted controls missing. |
| 54 | PrOntoQA | Partial | Partial | Partial | 500 PrOntoQA prefixes. Original label likelihood unavailable. |
| 55 | CLUTRR | Partial | Partial | Partial | Archived score only. Preserve hop coverage and label order. |
| 56 | ARC-Easy | Partial | Partial | Partial | 400 ARC-Easy prefixes. Raw and normalised choice unavailable. |
| 57 | LAMBADA | Partial | Partial | Partial | 600 LAMBADA prefixes. Original likelihood protocol separate. |
| 58 | Story Cloze | Missing | Missing | Partial | December 21 reference recovered. No runnable adapter. |
| 59 | RACE Middle and High | Missing | Missing | Partial | Both historical splits visible. No current runner. |
| 60 | SciTail and SNLI | Missing | Missing | Partial | Separate historical results visible. No current runners. |
| 61 | MNLI matched and mismatched | Missing | Missing | Partial | Both historical populations visible. No current comparison. |
| 62 | GPT-1 synthetic controls | Missing | Missing | Missing | Registered synthetic controls lack label likelihood. |
| 63 | GPT-1 local development | Missing | Missing | Missing | TSV inputs and validated scorer outstanding. |
| 64 | GPT-1 qualified transfer and Scores | Missing | Missing | Missing | No qualified transfer run or milestone scorecard. |
| 65 | Transfer, Curves, Efficiency, Graph, History | Missing | Missing | Partial | Graph, History and scale plots present. Transfer and efficiency dashboards incomplete. |
| 66 | COMPOSE and future milestones | Missing | Missing | Missing | Research reference only. No programme dashboard. |
| 67 | Training, acquisition and checkpoints | Improved | Improved | Partial | Fit, append and reopen. Acquisition rules visible on scale runs. No live discovery stream. |
| 68 | Training and validation curves | Missing | Missing | Partial | Validation curves and full-credit transitions. Training loss unavailable. |
| 69 | Performance and learning efficiency | Partial | Partial | Partial | Public storage, inspection work and held bits saved per added story. No live training clock or reuse attribution. |
| 70 | Regression analysis | Partial | Partial | Improved | Verified arbitrary gains and regressions on the pinned TinyStories panel, including unknown bucket identity and per-target credit. |
| 71 | Historical and scale comparisons | Partial | Partial | Partial | 17 historical results with provenance, three matched scales and paired suite cases. Historical scoring remains incompatible. |
| 72 | Learning Inspector | Missing | Missing | Partial | Arbitrary paired rows, coordinate comparison for same-repository revisions and joint restoration. No per-use edit. |
