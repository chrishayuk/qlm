# Native acquisition and graph convergence

> This audit predates the [native acquisition CLI and cold reload](occurrence-acquisition.md). The [roadmap](../../ROADMAP.md) tracks the remaining work.

Source audit, 19 December 2026. Immutable baseline [main 681bedcd](https://github.com/chrishayuk/qlm/tree/681bedcd),
[pretraining ad60c254](https://github.com/chrishayuk/qlm/tree/ad60c254/python/research/del4_native_1),
[plan #218 at b80b438b](https://github.com/chrishayuk/qlm/blob/b80b438b/docs/architecture/unification-plan.md)
and [native-0 plan](https://github.com/chrishayuk/qlm/blob/ad60c254/python/research/del4_native_1/NATIVE-0-PLAN.md).
One integration owner handles engine, pretraining and mid-training. The independent guardian
reviews the resulting heads. Delivery decides empirical acceptance. New fits, capability
expansion and promotion stay paused during consolidation.

## Shortest path to native-0b

Start with **one replayable ownership prediction from ordinary text**. A relationship edit
must move the correct prediction in the loaded model. Record occurrence ids and directed
dependencies through the read, selection, observation, revision and replay. An identical
answer from a pooled sentence or a supplied graph cannot establish that result.

| Review unit, in dependency order | Remove in the same change | Exit evidence |
|---|---|---|
| 1. Protect the Rust boundary and import the verified corpus contract | Prototype exception, unchecked pairing, implicit END conventions (DB-37) | Refuse wrong hashes and unequal lengths before any output. One END per sentence, independent stories. Freeze the old streams for comparison. |
| 2. Complete the shared write, eligibility and execution contracts on the active path (E1–E3, S1) | Direct producer writes, stringified failures, independent invocation and effect execution, one producer per review | Reject a late failure without state change. Compare accepted writes, costs, provenance, as-of reads and replay. |
| 3. Restack #227, #229, #235 in that order. Review each against its actual parent | First-match identity, skipping a pending token, foreign revision reads | Two namesakes, waiting then binding, both revision swaps, genuine superseded reads and selective invalidation. |
| 4. Finish D2 and take #241 as the negative control. Build S3 through the same session writes | Duplicate held execution, fixture-only holders (DB-38), re-parsed quantity frames and role flags | One computation, independently editable witnesses, ordered repeated operands, two holders including namesakes, current and as-of replay. |
| 5. Converge acquisition and inference (E5, DB-37). Make the Rust CLI the caller | Python mechanisms below, array-derived fit rows and the exact read's private addressing | At every target before push, match graph witnesses, context, logits and terms. Include document resets, corrections, replay, cancellation and capacity failures. |
| 6. Admit only fully wired format-3 bundles, then L1–L3 | Duplicate assembly, pooled operand mean, word gates, reclassified slot and word-keyed continuation, standalone semantic stores (E6) | Validate spelling and numeric dependencies, slots, templates, capabilities and policy provenance before writing. Round-trip one edited graph. Learn from directed paths only when fitting resumes. |
| 7. D3, D4 and the five decisions on the same path | Forced single explanations, forgotten waits, duplicated reductions and coupled allocation | A 1% witness wins at 99% across a sentence boundary. Binding wakes exactly its dependents. Vary Extend and Retain independently at fixed immediate support. |
| 8. Qualify 0b-S, then L4 and 0b-A | Fitted operation-symbol prerequisite and obsolete execution routes | Supplied primitives carry provenance. Swap in fresh acquired programs using the identical executor. An unseen name must be selected, executed, saved and reloaded. |

Each row can require several small PRs. Units 1 and 5 can test the base path before S3.
Keep supplied and acquired lineage distinct. Require an independently held-out reversal,
removal, inverse and irrelevant-edge control with fixed text and parameters, equal budgets,
unchanged unrelated bindings and no stale dependents. Count a cut as incomplete. Test the
same five decisions on ordinary continuations. No sealed examples enter acquisition.

### How to test ordinary language prediction

At acquisition stack `b7ced9d9`, `fit/native.rs` observes the live session before a push,
but its linear readout consumes `session.base().readout_input()`. The native-0a driver
sets all seven computational policies to absent. Graph observation establishes the source
of a row. It does not establish that a relationship affected that row or the prediction.

After acquisition and identity integration, use one sequence of replacements for numeric
and ordinary predictions. Keep the same production session, graph edits and evidence.

1. Construct holder, unit and event roles from text. Remove string-derived role guesses
   (LI-2, LI-3). Show the unedited graph first. Pin each role to an occurrence and revision.
2. Replace the sentence mean in `quantity/scorer` (LI-4). Fit from ordered paths returned
   by Address. Reverse a role and show which candidate and score term changed.
3. Remove lexical `gate_key` in `compose/numeric.rs` (LI-5). Distinguish action eligibility,
   Extend and Select. Withhold a required role, verify the unresolved dependency, then bind it.
4. Replace early reduction with Retain and evidence-driven reweighting before Commit.
   Trace a weak witness through later evidence and a correction that affects only its branch.
5. Remove word-keyed post-read continuation in `slots/read.rs` (LI-7). Use the same addressed
   witnesses for a nonnumeric next word. No special prompt, answer mode or separate predictor.

Predeclare two plausible nonnumeric continuations and the expected direction of their
log-odds change. Use held-out narratives without arithmetic or an explicit question.
Score the unchanged prefix before observing the target. At fixed text, checkpoint and
budgets, swap just the relevant binding, undo it, and separately add an irrelevant edge.
Record both target probabilities, the full distribution, addressed paths and revision pins.
Require the predicted shift, restoration on undo and invariance under the irrelevant edit.
Repeat after reload and replay. Count missing constructions and exhausted runs in coverage.
Report ordinary held-out perplexity and cost alongside these pairs. A numeric success or
a hand-built relationship alone leaves this test open.

## What actually exists

* The Rust CLI in `qlm-cli/src/main.rs` runs block, story and composed requests.
  `qlm-synth/src/bin/qlm-synth.rs` accepts acquisition requests and merges libraries.
  There is no continuous CLI workflow from prepared documents to a fitted, editable native
  checkpoint with reloaded capabilities. Rust kernels exist for PPMI/SVD and relevance in
  `qlm-block/src/fit`, penalised readout in `readout/linear.rs`, synthesis in `qlm-synth`
  and native writing in `sections/native.rs`. Reuse them.
* Format 3 admits `exact_memory`, `mixture`, `composition`, `occurrence_read`, `clause_read`, `selected_read` and, for a [program read](program-read.md), `capabilities` as sections
  (`sections/mod.rs::NATIVE_READS`). Its policy groups must be null. Enabling flags
  or relaxing the allow-list alone would violate the loader's contract.
* `compose/session/reads.rs::stack_recorded` starts at the story distribution and
  executes ordered steps. `exact/operator.rs::context` reads live Token nodes directly.
  `mix.rs::log_linear_recorded` uses the shared reduction. The full decision contract
  remains open. `cycle/writes.rs::entity`, `invoke/step.rs::invoke_step`,
  `effects/mod.rs::apply_versions_counted` and direct graph mutations remain.
* `compose/numeric_step/frame_state.rs:248` reconstructs a tokenised frame, distinguishing
  recorded, pending and text segments. `quantity/holders.rs` checks supplied evidence.
  `quantity/scorer/templates.rs:94` still pools words, `offer.rs` and `boolean.rs`
  call `gate_key`, and `quantity/scorer/mod.rs:208` can stop at MissingSymbol.
  S3 needs production holder, unit and event construction. #235 covers revisions only.
* Main passed 22 named QLM-ARCH tests and four structure tests locally. These include
  supplied-state controls. The [six conditions](status.md#the-del4-promotion-conditions-by-the-code)
  remain **0 met, 4 partial, 2 unmet**. Keep LI-1–9 and LH entries open until their own
  production and causal gates pass. This assessment closes no identity or history loss.

## Integration inventory

Before the audit there were 26 remote heads, 41 local branches, 48 worktrees and 16 open PRs.
All were inventoried, including detached worktrees. No other worktree was changed.
Git merge-tree simulations used temporary objects. A clean simulation establishes only textual compatibility.

| Heads | Disposition |
|---|---|
| #218 b80b438b, #233 59b3661b | Reconcile proposals with shipped code. E4, bounded slot history, common identity writes and deferred alternatives have advanced since the plan's opening tables. Keep its debt IDs. |
| #241 d05bf443, #225 a84cacf2 | Both apply to main. Guardian comments cover those heads. #225 remains draft with [conditional delivery acceptance](https://github.com/chrishayuk/qlm/pull/225#issuecomment-7871520852). Requalify any changed head. Preserve DB-39 for undecidable reuse. |
| #227 8c038489 | Local semantic branch 0112a550 trails the actual PR, held as own/227. Main conflicts in cycle/mod.rs. The previous guardian was recused from the implementation. Require independent review. |
| #229 5a9e0348 | Forked at 0112a550. Conflicts with #227 in compose/reconstruct/authority.rs and slots/retention.rs. Eight conflicts against main directly. |
| #235 5525de08 | Draft stacked on #229. Preserve revision pins when restacking. |
| #160 979d1425, #166 ffac99fa → #169 7290fa7b, #170 019f0480, #177 890ffff9 | Graph-row intervention, loading, inspection, throughput and profiling drafts. Recover relevant tests first. Keep performance work outside the semantic change. |
| #167 f69a5c9f, #174 340fa971, #178 9229bccb, #188 39ef208b | Synthesis evaluator, spelling, distinct derivations and segmentation drafts. Check parity, occurrence identity and shared execution before reuse. Avoid opt-in duplicate semantics. |
| ad60c254, 20dd12e9 | Pretraining adds 46 files under research from 59d2008b. No remote mid-training head. S1b stamp changes conflict in graph_edit, read_log and compose_graph. Recover tests separately. |

Preserve local-only D2 variants 0b533b63 and 69c6de21, evidence work a0f12b88 and
retention work 3d1145b9. Compare against successors before considering deletion. Eleven
pre-existing worktrees had tracked or untracked changes. They cover constitution,
comparison witnesses, decision probes, evidence-on-205, mask terms, mention probes,
Python composition, version retirement, delivery preview, synth-write (an empty file)
and workbench. A clean Git status alone says nothing about ignored artifacts.

### Reproduced blockers

On temporary source archives, the following assertions failed after their controls passed.

* [#229](https://github.com/chrishayuk/qlm/pull/229#issuecomment-7865118372).
  Assign token 0 to labelled entity 4, append the same word and mark the new token pending.
  `resolve` reports Pending. `slots/support.rs::focus_set` returns token 0 with entity 4 at
  weight 1 instead of Waiting. Resolve pending before the nonempty-candidate filter and test
  the sole-labelled-entity case too.
* [#235](https://github.com/chrishayuk/qlm/pull/235#issuecomment-7866178434).
  Give A and B distinct revisions by two valid writes. Both own reads succeed.
  `revision_candidates(A, revision(B))` also succeeds. Validate ownership, head uniqueness
  and predecessor chains. These are supplied-state counterexamples, with frequency on text unknown.

### Population and quality

Verified the two pinned manifests and all three text and ID hashes and lengths against the local
archive. Statistics has 74,688 sentences in 5,000 stories, readout 162,581 in 9,692, held-out
27,920 in 1,895. The existing `documents` drops the second line for two lines and one ID.
Changing [1,1] to [1,2] changes grouping. `amend_a1` checks lengths but omits the input ID hash.
No corruption was observed.

The concatenated acquisition stream has 3,147,620 tokens including sentence END.
Each story has at least 38 tokens. With identical tokens, resetting windows at each story
removes 4 × 14,691 = **58,764 of 3,147,616 five-token occurrences (1.867%)**.
This is an exposure count, not a quality estimate. Count distinct left extensions globally
after windowing per document. Test zero-count prefix rows and normalization. Declare any
added start prefix as a separate change from resetting windows.

Archived `DEL4-native-0-fit/N0a-r2xc-2026-12-19`, engine 5f56db82 and checkpoint ce97f149,
reports 3.98847 bits (perplexity 15.873) on 85,227 shared positions versus frozen B2Y
3.5063 bits (about 11.36). Base alone scores 5.22293 bits. The recorded control covers
100 positions. Base fit took 4,196 s at 3.45 GB peak, composition about 26 s at 11.7 GB.
Throughput missed the registered load limit. Ownership for native-0b remains unmeasured.
No new fitting, quality run or checkpoint promotion is claimed.

See the [Python debt register](python-debt.md) for authority and removal tests.

## What a native acquired program needs (inventory, 27 December 2026)

A read-only inventory at `cbb764f4`, made so that the engine owner could decide how a format 3 checkpoint carries
an acquired program through ordinary execution. Four claims were checked against the source by hand (the admission
condition, `NATIVE_READS`, `runs_a_capability`, the `sections_base` requirement); the rest is a reading with file
and line, to be verified where the work cuts. `P` is `crates/qlm-program/src`, `B` is `crates/qlm-block/src`.

**What exists.**

- Program graphs: `ProgramGraph`, `Operation` (`P/graph.rs`). Identity: `capability::Id`, the SHA-256 of the
  canonical form and the semantics name; `execution_id` covers the physical layout (`P/capability.rs`).
- A library closed under dependency and validated on read (`P/capability.rs`); `library_identity` in
  `B/sections/mod.rs`.
- Entry points: `call`, `call_one`, `call_traced` (`P/exec.rs`); `call_checked`, `call_checked_under`
  (`P/exec/checked.rs`); `Projection::call` and `call_pure`, flat operations only (`P/exec/projection.rs`).
- Budgets: `Work`, `StepBound`, `BitLimits`, contract `Limits`. Records: `Receipt`, `Traced`, `provenance_id`.
- The session route `scoped::Bound` (`B/invoke/scoped.rs`), used by `graph_calls`: a push settles, reacts per
  step and writes each result as a Result node (mode Acquired, `by` the program id); a missing link writes a
  pending Event node with what it needs and what it spent; a failed push rolls back by replay.

**What format 3 admits.** `NATIVE_READS`: `exact_memory`, `mixture`, `composition`, `occurrence_read`,
`clause_read`, `selected_read`, `capabilities`. A library is admitted only for the read that runs one of its
programs (`B/model/native_config.rs`), which today means the occurrence read's program form. That form is a
read policy, not a graph: a capability id, symbols, a weight, limits and text settings, over an operation that
must be flat and read-only with one input (the Token count) and two outputs, run through `Projection`.

**Why `graph_calls` is not native as written.** It is not in `NATIVE_READS`; its loader requires
`provenance.sections_base`, which format 3 refuses; it excludes every section but `capabilities`; and its only
writer is the typed writer of formats 1 and 2. Format 2 therefore stays as the container of the sections
format 3 refuses until each has a replacement (owner, 27 December 2026).

**What a checkpoint stores.** `capabilities` holds whole program graphs by id; `occurrence_read` (version 4),
`numeric_read` and `graph_calls` refer to them by id. No checkpoint refers to a library outside itself.

**Reconstruction.** Replay starts from the recipe and the log, not from the graph alone, and runs the programs
again. Authoritative nodes are Tokens, Sentences, Capabilities and committed Results. Whether a scoped result is
committed or derived is not stated anywhere it could be read; it has to be settled explicitly.
`replay_difference` needs the same graph bit for bit at the same ids.

**Documented bars.** `capabilities.md` (validated domains): the owner's requirement before a delivered model
contains acquired programs, including domain checks at execution; format 3 does not admit
`execution_contracts`, and the program read calls `Projection`, not `call_checked`. `program-read.md`: flat
programs only, and END does not separate "finished" from "gave up" (DB-78).

**Not found.** No search produces the program-read form. `capability_address` is loaded and no composed session
reads it (from `status.md`, not verified in code). `cycle/invoke.rs` and the numeric read's settlement were not
read in full.

**The order decided** (engine owner, 27 December 2026): first checked execution with contracts admitted in
format 3 on the existing occurrence-program route, which meets the validated-domains bar for the one acquired
program already in ordinary execution; then a native session route for `scoped::Bound` with a native writer
and no `sections_base`, so that a program reads Result and Quantity nodes and writes Result nodes or a pending
Event.
