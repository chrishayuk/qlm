> Historical assessment from the preview programme. See the [current Workbench guide](../../workbench.md) for supported commands.

# QLM Workbench product audit

30 December 2026 · Research preview `3bc18f0a` · Native macOS · Decision requested before implementation

**Keep Stable available. Preserve Research as the working laboratory. Restore Chat in the same native application before treating Research as the everyday replacement.** The clearest test is a second turn. Stable sent it and kept both replies. Research takes a new prefix, replaces the result and keeps no conversation. Its seven workspaces contain no chat composer or chat library.

**Block two scientific claims immediately.** A valid next-word prediction can fail to display when its evidence comes from the prompt. The current comparison UI can also compare different vocabularies of the same size. Freeze the successful 100 → 120 run with its provenance. Treat the panel as exploratory. Neither the four regressions nor the improvement in average bits establishes a cause or an increase in learning efficiency.

The local illustrated edition contains 44 application-window captures. The earlier [benchmark inventory](workbench-parity.md) provides individual numbers, dataset locations and protocols. The [verification record](workbench-verification.md) describes the original app checks. This audit supersedes earlier statements about which historical builds could be exercised. No feature changes are part of this review.

## What actually ran

| Application | Journey and result | Limits of the evidence |
|---|---|---|
| 0.7 build 12 | Signature-verified copy of the retained bundle. Retry failed at history load. File → New Experiment opened Benchmarks, checkpoint, group, measures and run history. | No fresh score claimed. The original app and saved library were left intact. |
| 0.7 build 13 | Same history failure and recovery. Opened LT-94, 94 tests and 82 eligible. Run history read DEL4-base-3 6/82. Baseline picker correctly refused an incompatible pair. | A saved score is distinct from a rerun. |
| 0.7 build 14 | Rebuilt the archived Swift, Python bridge and Rust extension on exact base `bca9a827` with the untracked 21 December salvage. Ran LT-94, CAP canonical and graph inspection in a temporary session. | Original installed binary unavailable. The original default profile failed on missing ef9570a. Explicitly selecting the bundled experimental B2Y profile worked. No silent substitution. |
| Review 0.7 build 15 | Opened Chat, Compare, generation settings, Playground, Suites and every Milestones tab. Ran all eight synthetic controls on B2Y experimental. | GPT-1 qualified QLM coverage 0/8. Transfer shows reference gains. Curves, Efficiency, Graph and History need qualified report inputs. |
| Native 0.8 build 15 | Rebuilt PR 279 at `49ae5ba7` with exact engine `f3ae288b` and manifest `94212cdc…`. Package checks passed. Recovered through New Experiment. Ran four independent prefixes twice. END first 3/4 both times. | Same build number as Review, different app and protocol. No expected labels or accuracy. |
| Stable Preview 0.2.0 build 17 | Two temporary turns, token expansion, inspection, replay action, model and engine settings. In an isolated notebook, sent a message, renamed, exported, switched away and back, copied both roles and verified the clipboard in Search. | The available checkpoint answered immediately. Mid-generation Stop, deletion, switching live servers and destructive migration were not exercised. |
| Research 0.3.0-dev | Native fit and append, model rediscovery, pinned prediction, generation, witness pages, graph, replay, paired evaluation, saved history and cancellation. Verified the separate occurrence-model intervention notebook. | No Foundation chat, per-target regression trace, historical suite runner or Foundation withdrawal in this build. |
| DEL4 Preview | Extracted the original terminal front end and attempted both interactive chat and info. The integrity checks refused the missing ef9570a Python extension and CLI. | A terminal application. No graphical window to capture. Preserved the failure instead of routing the historical session through another engine. |

**Reproduction details.** Builds 12 and 13 were held as `previous` inside the later installers, with their original signatures. Build 14 came from `qlm-archive/worktree-salvage-2026-12-21/qlm-workbench/untracked.tgz`. The tracked patch was empty. Its profile used model `08a5777f4afa…`, engine `bca9a827…`. The DEL4 terminal archive came from the sibling `qlm-del4-preview` salvage. Native build 15 used the matching frozen checkpoint `072b4119…` from Stable, with its own required engine. Research and installed Stable kept separate bundle IDs. No historical apps were replaced.

## Chat parity

Status is relative to the local research preview. **Retained** means the workflow survives, **Improved** adds a demonstrated capability, **Partial** has a meaningful gap, **Missing** has no equivalent route, **Broken** fails a valid request, **Superseded** has a replacement serving the same purpose and **Retired** is an explicit recommendation about a mechanism. Evidence marked source or menu is weaker than an executed action.

| Capability | Status | Evidence and restoration test |
|---|---|---|
| Conversation and composer | Missing | Stable uses a bottom composer, alternating turns and direct inspection. Research only has a prefix field. Launch → type → Return → see a reply without creating an experiment. |
| Multi-turn context | Missing | Stable accepted “Once upon a time” then “What happened next?”. Session.swift passes prior prompt and decoded output to TranscriptPrompt.next. Verify the actual input bytes, separators and history-off mode. Never imply preserved working state from transcript replay. |
| Conversation sidebar | Missing | Stable shows grouped conversations beside the active thread. Keep the current thread selected on inspection and return. |
| New and switch chat | Missing | New Chat preserved the renamed test chat. Switching back showed its saved answer. Retain separate drafts and scroll position. |
| Rename, pin, duplicate, archive | Missing | Rename succeeded. Pin, duplicate and archive are menu or source evidence. Test isolated copies across restart. |
| Delete and recovery | Missing | Delete Chat was visible. No deletion performed. Restore a clear confirmation and recovery path. |
| Temporary conversation | Missing | Stable showed Temporary, both turns and End Temporary. Check disk, search, export and crash boundaries in an isolated profile before promising privacy. |
| Search and commands | Missing | Search accepted the two-role transcript. Restore keyboard access to chats, models and workspaces. |
| Copy answer or conversation | Missing | Copy All returned both prompt and answer. Stable also offers message copy and selection. Preserve exact text, model identity and explicit END presentation. |
| Export one chat or notebook | Missing | Exported a 389-byte .qlmpreview with action, limit, title, checkpoint and reply. Notebook export excludes drafts. Research snapshots cannot substitute for conversation exchange. |
| Read old conversations | Missing | 12, 13 and native 15 blocked at incompatible history. Support read-only inspection of bounded, versioned records and safe startup without a library. Never load historical model internals. |
| Conversation replay and fork | Missing | Stable exposes replay and source supports branching. Replaying an old message must create a new run, preserve the old reply and report differing identity. |
| Checkpoint selection | Improved | Research verifies explicit revision pins and keeps parent and child available. Restore the chat chooser, compatibility feedback and pending-switch protection. |
| Engine configuration | Missing | Stable offered own engine, port, connect and restart. Research embeds a fixed child. Provide one connection sheet with worker identity, readiness and failure reason. |
| Model switching inside a chat | Missing | Stable exposes serve and inspect paths. A complete switch between working servers was not proven. Offer branch from transcript, restart or cancel. Never quietly mix two model identities. |
| Menu bar, keyboard and typography | Missing | Stable History.swift and Workbench.swift expose new chat, search, inspector, text size and tray actions. Restore shortcuts and VoiceOver names for everyday actions. |
| Stop and partial replies | Partial | Stopped a live Research evaluation without a new report. Stable has cancellation and partial-action handling in source. No successful mid-reply cancellation proven. Require a terminal status and saved emitted prefix. |
| Settings per reply | Partial | Review showed greedy limits. Stable local inspector supports sampled configuration. Research exposes seed and budget, with temperature in the occurrence path. Save actual engine settings with each turn. |
| Transcript to graph | Missing | Stable provides inspect-first-token and expandable positions. Make each sent turn a permanent link to its recorded prediction, including incomplete evidence. |

## Prediction and inspection parity

| Capability | Status | Evidence and restoration test |
|---|---|---|
| Unrestricted next word | Retained | Foundation returns a ranked next-word row for a pinned exact-case prefix. Test prompt-local evidence as well as corpus evidence. |
| Ranked alternatives and raw mass | Improved | Top outcomes, probabilities and all 1,593 vocabulary entries by ID. Preserve rank, raw mass, unknowns and unsupported gold. |
| Correct-answer probability | Partial | A known word can be looked up manually. A labelled target, its exact mass and representability are absent from batch reports. |
| Candidate choice, ties and phrase | Missing | Build 14 switched measures on the same run. Restore the original choice surface, phrase rules and tie policy. Top-k filtering is invalid for this purpose. |
| Generation and seed | Partial | Seed 42, three steps produced “tail. They played” after the prefix. Foundation lacks the older step, greedy and temperature controls as a complete set. Only expose declared sampling modes. |
| Single-step generation | Partial | Budget one generates a step. Appending its text as a fresh prompt loses generated provenance. Require a verified position or session continuation. |
| END, UNK, abstention | Partial | PR 279 counted immediate END, duplicate prompts included. TS-001 has no END and stops on UNK or limit. Show exact stop cause even with no decoded text. An abstention needs explicit engine semantics. |
| Independent batch | Partial | Native ran Once upon a time, hi, the Lily/Sam apple/pear prefix and hi again. Research only has the 32-case labelled baseline path. Restore unlabelled batches and preserve duplicates, order, failures and budgets. |
| Occurrence and step evidence | Partial | Stable exposes input and output IDs plus selected generated reads. Foundation shows generated IDs, mass and digest, with witnesses tied to the original prediction. Never attach initial evidence to a later generated word. |
| Prompt-local evidence | Broken | The signed app failed on `zzprobe girl zzprobe`. The public worker returned outcome 5, form girl, line 0, anchor 0 → 1, story null. FoundationRow.swift requires an integer. StudyInspector.swift assumes a numbered story. Show prompt versus training provenance explicitly. |
| Failure state | Broken | The generic missing-data error left the previous “Once upon…” row visible beside the new prefix. Keep prior results visibly dated and separate. Never attribute a stale answer to the new request. |
| Progressive graph inspection | Improved | Selected girl at 20.1463%, 35 matching witnesses among 87 votes. Offset 4 returned another four. Keep pagination bound to digest and outcome. |
| Visual graph, Attention and Decisions | Partial | Build 14 opened a 32-node, six-link snapshot for LT-001. Attention and Decisions explicitly reported missing evidence at that step. Research offers a witness list and references. Add direct navigation to returned nodes, dependencies and observations. |
| Relationship removal and undo | Partial | Occurrence baseline 25.297% → 0.396% → exact restoration with unchanged control. Foundation UI has no withdrawal. Runtime's newer joint-standing control has broader scope than a single relationship. |
| Intervention notebook | Partial | Baseline supports before, removal, unrelated control and inverse. Foundation saves one observation and notes. Preserve original, control and restoration, plus request and effects, as independently reopenable steps. |
| Side-by-side predictions | Improved | Compared the 100- and 120-story revisions. Current action takes the first four open models. Provide explicit checkpoint selection, matched input and changed ranks. |
| Replay and provenance | Partial | Exact cold reply and stale digest refusal passed. Prompt history requires manual saves. Restore searchable run names, hashes, settings, branches and case provenance. |
| Discovery by private layout | Superseded | Public info, model.info and pinned open replace historical folder guessing. Keep rescan and compatibility feedback. |
| Legacy engine imports | Retired | Retire the Python bridge and historical model loaders from the new app to preserve the public Rust boundary. Preserve archived binaries, serialized observations, scorer definitions and reproducible historical execution separately. |

## Benchmark coverage

**Read the evidence column literally.** Registered is a target or definition. Implemented means a runner exists. Measured means a result survives. Rerun means the audit exercised it. “Reference” in Research means a displayed historical value only. A missing runner remains missing even if an archive table contains its scores. Detailed denominators, reductions, files and individual reference values follow in the benchmark appendix.

| Task or workspace | Research status | Historical evidence and present scope |
|---|---|---|
| TS-001 TinyStories | Improved | Executable through Research. Same 16,261 targets, 2,825 unknowns, 96 stories better and four worse in total bits. Previously examined validation [100,200), exploratory only. |
| Perplexity and bits | Partial | Research displays bucketed bits per target. Newer Runtime reports bucketed perplexity 124.13 → 113.06 separately. B2 known-word perplexity 11.96 and rolling all-position 22.79 are different populations. |
| Checkpoint comparison validity | Broken | StudyScores.panels checks coverage and vocabulary size but lacks the vocabulary digest, split and scorer contract. Equal vocabulary counts do not prove equivalence. Newer Runtime compare accepted the matched reports and refused a changed vocabulary hash in this audit. |
| Suites and test browser | Missing | 0.7 had suite, model, group, eligibility, row status, Stop, measures and graph. Restore a browsable catalogue with a working command or an explicit reason per model. |
| Lily & Tom LT-94 | Partial | Build 14 reran 6/82 unrestricted, 18/82 choice and 3/82 phrase. 12 N/A. Research reference only. Retain RELCON-LT v0.2, name swaps and representability. |
| Lily & Tom Apple stories | Partial | Separate 22 checks including shared context, measured 4/22 in two saved runs. Reference only. |
| WRRU | Partial | Historical model evaluated on the same population. 0/82, 12/82, first END 77/82. Reference only. Binding is the limited diagnostic in Review. |
| CAP canonical | Missing | B2Y experimental rerun 2/3. Next generated ID v1. No Foundation runner. |
| CAP development and 18 slices | Missing | 845 examples, ranked gold, no independent addition of slices. Archived bench.py runner. Not rerun at full size. |
| CAP v1 paired families | Missing | Eight measured families and independent candidate-choice scores from the external B2 logs. 200 matched pairs per family. |
| CAP-001 through CAP-015 | Missing | Design catalogue, including Wug, Bat/Play, John, Lily/Mia and Snake. Partial historical implementations only. Important's mapping remains unverified. |
| Arithmetic | Partial | External measured ten-subtask mean 90.32% with supplied machinery. Research reference only. Keep the separate native first-line protocol. |
| SVAMP | Partial | External numeric-match 17.33%, separate native 15.67%. Reference only. |
| GSM8K | Partial | External flexible 1.36% and strict 0%. Both preserved as references. |
| bAbI | Partial | External full exact match 34.95%. Subsamples and forced-location variants separate. Reference only. |
| PrOntoQA | Partial | External true/false likelihood 51.60%. Reference only. |
| CLUTRR | Partial | External 18-way likelihood 5.82%. Reference only. |
| ARC-Easy | Partial | External raw 26.05% versus normalised 24.83%. Raw reference only. |
| LAMBADA | Partial | External continuation accuracy 8.40%. Reference only. |
| Story Cloze | Missing | Documented for overlap control. No verified executable historical task or result found. |
| RACE Middle and High | Missing | Reserved populations. Neither split established as executable. |
| SciTail and SNLI | Missing | Owner catalogue. No verified runner, frozen split or result found. |
| MNLI matched and mismatched | Missing | A diagnostic MNLI task exists. No separate validated matched and mismatched full result identified. |
| GPT-1 synthetic controls | Missing | Review's B2Y experimental profile completed 31 items across all eight tasks. CoLA undefined, SST-2 50, MRPC 0, STS-B 41.49, QQP 0, MNLI 33.33, QNLI 50, RTE 50. Keep each native unit and tie rule. Never average as a GPT-1 qualification. |
| GPT-1 local development | Missing | Review parses per-task local TSVs and scores label likelihood. No fresh external TSV run. Keep excluded and failed cases explicit. |
| GPT-1 qualified transfer and Scores | Missing | Eight-task fine-tuning reference 59.9 scratch and 74.7 pretrained. Review showed QLM 0/8 measured. No qualified aggregate report in the audited inputs. |
| Transfer, Curves, Efficiency, Graph, History | Missing | Visited all five. Transfer displays published task gains. Remaining measurement panels reported Unmeasured. Restore qualified report ingestion and actual execution separately. |
| COMPOSE and future milestones | Missing | COMPOSE has external research artifacts. 2017, GPT-2, GPT-3, Modern and MBPP entries are plans or registrations. Do not promote targets into runs. |
| Training, acquisition and checkpoints | Improved | Train and append, input snapshots, stage timing, approval counts, graph sizes, CPU and published revisions work. Retain raw receipts and attempted costs. |
| Training and validation curves | Missing | The existing chart uses stories on its horizontal axis. A learning curve requires a checkpoint sequence. Require fixed populations across pins, units, acquisition attempts, held-out and training loss, reuse and failure costs. |
| Performance and learning efficiency | Partial | Training clocks and evaluation wall time present. Peak process memory, model storage, throughput and comparable total cost need named scopes, including failed search and scratch controls. |
| Regression analysis | Partial | Jump to total-bit gains and losses works. Story 72 lost 4.829 bits across 110 positions. Individual failure, changed computation and causal explanation are missing in the package. |
| Historical and scale comparisons | Partial | Runtime supplied external matched Foundation, F1 and statistical series at 100, 1,000 and 10,000. B2Y explicitly unmatched. No compatible Research import or fresh execution for these series. |
| Learning Inspector | Missing | New proposed workflow. Distinguish observed behaviour, execution evidence, retained ability and experimentally verified causal influence. |

## Scientific and interaction risks

1. **Never show a previous answer as current.** Reproduce the null-story issue with the 100-story pin, limit 4, offset 0, distribution true, zero generated tokens. Positive cases must include prompt-only, corpus-only, mixed pages and exact cold replay. A different prompt or model makes the preceding result historical immediately.
2. **A pair needs a public comparison decision.** Confirm engine identities, vocabulary hash, tokenizer, split, ordered case IDs, scorer, eligibility, units and exposure. Use Runtime's paired report. Quarantine existing unsupported comparisons as exploratory. Do not compute qualification by checking totals in Swift.
3. **The four stories need causal investigation.** More training changed both the evidence and the distribution. Joint-standing withdrawal tests a policy. Only a narrower supported intervention can test a specific observed relationship.
4. **Recovery must work before migration.** Three archived builds blocked on an unreadable library. Offer a clean temporary workspace, inspectable originals, a backup and explicit migration. A retry button alone is insufficient.
5. **Keep costs honest.** Current TS-001 was run with a debug worker. Report wall, CPU, resident peak, storage, stage and device separately. Curves require matching denominators and comparable resource accounting.

## Product review

**Chat.** Stable's bottom composer stays visible, the temporary state is prominent and each reply can open its evidence. The most useful design detail is the short path from the answer to the first token. The cost is a dense mixture of navigation, utilities and history in one sidebar. Keep the transcript central, group conversations below search and put secondary actions in the message menu.

**Playground.** Research makes raw mass and individual words easy to scan. Selecting a word abruptly changes workspaces. The selected model in the header can differ from a saved observation. Keep the recorded prefix, checkpoint, step, provenance and Back action together in a split inspector. Distinguish the live editor from the immutable recording. Put source IDs in a copyable disclosure, with readable model names in the main list.

**Laboratory.** Evaluation mixes historical references, a Foundation panel and baseline diagnostics with different rules. The main chart can sit below the window fold. Put task and compatibility first, then score, denominator and delta, then cases. Mark a loss with text and symbol as well as colour. Keep a pinned comparison header while the table scrolls. Defaults should expose the selected learner's applicable actions. Preserve unavailable tasks with a reason and required contract.

**Native quality.** Use standard Mac toolbars, sidebar selection, resizable split views, native tables, inspector toggles, system typography and monospaced digits for aligned values. Use one accent for selection and reserve red for failures. Respect reduced motion, keyboard focus and VoiceOver. Repeated automation failures on an earlier archive layout cleared when rows were simplified. The current archive was read successfully. Test minimum window size, light and dark appearance, large text, focus traversal and a screen reader before release. No frame-rate, accessibility conformance or latency guarantee was established. Foundation evaluation took 13.4 and 15.2 seconds for the two recorded runs. Stop worked during a repeat and no partial report appeared.

## Proposed unified architecture

One native shell with three primary destinations and a shared verified model picker. Chat is the everyday entry point. Restore the last workspace when reopening a document. Keyboard shortcuts switch destinations without discarding work.

| Destination | Primary surface | Inspector and cross-links |
|---|---|---|
| Chat | Searchable conversations, temporary mode, composer, Stop and retry | Select a token, open Playground on the recorded row, or save the turn as an experiment. |
| Playground | Exact prefix, history toggle, generation, candidates and selected checkpoints | Token strip, distributions, source occurrence and directed uses. Compare, branch or take the original into a notebook. |
| Laboratory | Models, Training, Evaluation, Experiments and Learning Inspector | A task result opens its exact case and step in Playground. A checkpoint pair opens the same case in the Learning Inspector. |

**Shared identity.** A record carries worker and model identities, prompt bytes, mode, budget, seed, stop reason, original public response, selected position and evidence completeness. An evaluation adds dataset, scorer, split, exposure and case IDs. Display metadata may include notes, selection, title, branch and parent link. Live selection never rewrites a saved observation. No execution on import. No application-owned predictor, learner, tokenizer, implicit conversion or private graph lookup.

**Learning Inspector.** Start with two pins and a declared population. Show gains, losses and unchanged controls, with cost and coverage above the list. Open a story, select a target, and inspect aligned raw probabilities, rank credit, witness provenance and changes to uses. Link approvals, reuse, qualification and standing only when the engine reports them. Separate newly reachable computations from newly observed executions. Reserve “forgotten” for reproducible prior success and later failure under a fixed protocol. Require an intervention and control before claiming a cause. Show unknowns instead of fabricating missing history.

## Restoration gates and ownership

| Order | Deliverable and responsible owner | Acceptance |
|---|---|---|
| P0 · preserve | Workbench · complete | Preview commit 3bc18f0a, checked local app, fixtures, original package hash, audit and separate historical builds. No replacement of installed apps. |
| P0 · correctness | Workbench with Runtime | Fix null prompt provenance, stale result display and protocol validation. Refuse a changed vocabulary digest. Verify prompt, mixed and historical rows, stale pages and full replay. |
| P1 · everyday Chat | Workbench owns UI and local records. Runtime owns execution, cancellation and request framing. Foundation owns generation semantics. | Launch → select Foundation → two turns → Stop a long reply → inspect → copy → export → reopen → replay with original retained. Test temporary isolation and archive recovery. |
| P1 · four regressions | Runtime owns position reports. Workbench owns comparison and navigation. Foundation owns evidence. | Open each loss and an unchanged or improved control. Link exact case IDs and engine-reported probabilities. Reconcile aggregate denominators, including UNK and ties. |
| P1 · interventions | Foundation defines the editable unit. Runtime publishes new pins and replay. Workbench names the scope. | On disposable copies, compare original, withdrawal, matched control and restoration. Check all affected rows and all gains. Show joint-standing controls separately from individual relationship removal. |
| P1 · historical suites | Runtime owns frozen runners and protocol status. Workbench owns catalogue and drill-down. Foundation provides model operations. | Start with LT-94, Apple stories, CAP canonical and development. Restore maths and GPT-1 diagnostics next. Require original coverage, unavailable states, scorer version and a per-case regression link. Bring back Table 5 references without fabricating a QLM score. |
| P2 · learning | Foundation and Runtime supply revision events, comparable resources and scratch controls. Workbench presents them. | Curves, matched prior architectures, Learning Inspector and scientific notebooks. Test gains and losses across intermediate checkpoints and endpoints with replayable evidence. |

Runtime reported a later position API and cancellable RPC. Foundation reported authority withdrawal and restoration. These are upstream capabilities, outside the audited package. Workbench communicated the requirements and two blocking defects directly to Runtime, and evidence and scope requirements to Foundation. The next implementation phase is paused for owner review.

## Preservation and test boundaries

Preview source commit `3bc18f0a586bb38c79114421e055eed0e4c1831b` is on
`workbench/tooling-review-20261230`. The working local zip is
`target/Workbench-TS001.zip` with SHA-256
`616de20ef9f1ea1765aa26271e4beb622c610ab6eafc89658fe977fed49d095d`.
Keep the sample next to the app. The preview was signed locally for
Apple silicon and macOS 27. The installed Stable release stays separate.
The temporary archive reconstructions are frozen audit references.

The single-file local edition is `target/QLM-Workbench-Audit.html`.
It contains original JPEG window captures, clickable enlargements, a
searchable matrix and the supporting protocol appendix. Screenshot files
stay out of the published engine tree because they can contain machine-local
paths and conversation labels. The separate evidence archive includes a
checksum list, bounded export from the audit-created chat and the exact
public response to the prompt-provenance failure.

Repository checks on the preserved source passed with 1,718 Rust tests,
Clippy on all targets with warnings denied, formatting, signature verification
and the separate Swift package checks. Runtime independently reported a
clean combined-source build from the pinned preview. Its later comparison,
authority and position endpoints do not retroactively change this parity assessment.
