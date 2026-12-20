# QLM roadmap

**20 December 2026 · [Engine baseline 57839f59](https://github.com/chrishayuk/qlm/commit/57839f59d9045104b27add8ddcaf1708e6cb7a39)**

Production integration is focused on correctness and consolidation.
The next research question is whether a pretrained QLM can learn a new procedure and keep its
existing language skills. The [native acquisition milestone](docs/architecture/occurrence-acquisition.md#20-december-2026--native-relational-acquisition)
established cold execution on a bounded research model. Transfer remains unmeasured.

## Stabilisation first

The [six-part review of 57839f59](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7892466272)
is a source audit. Treat suspected runtime failures as open until a regression
reproduces them. Keep the frozen acquisition result unchanged. Pause native-0b
and transfer fitting pending independent review of the consolidated tree.

| Priority | Work | Evidence needed to close |
|---|---|---|
| P0 | Protect main and harden CI | Require PRs and passing checks. Demonstrate that missing tests, incomplete answers and unauthorised changes fail. Reconcile Python retirement with the historical deletion commits. |
| P0 | Restore session integrity | Edit a token that changes word-start reads. Replay twice, undo and compare transition kinds and graph state. Force a failed read after a row or type write and check complete rollback. |
| P0 | Enforce graph contracts | Reject direct pending-role removal, non-finite weights and protected writes through Rust and Python. Propagate addressing errors. Exclude expired and stale operands from both invocation and capability addressing. |
| P0 | Preserve time and identity | Repoint after a value edit and reject a later Result under arbitrary node numbering. Test version retention with dead consumers and namesakes. Refuse duplicate vocabulary entries. |
| P1 | Consolidate implementations | Share operand selection, normalisation and dependency writes. Remove duplicate callers under parity tests. Record any remaining exceptions and their owners. |
| P1 | Version Workbench | Reconcile both local copies, track one build and pin its configuration. Dispatch by verified capabilities. Require Rust decoding, link restoration and score parity before using UI results for qualification. |
| P2 | Repeat independent review | Pin the combined revision. Re-run architecture, information-loss and causal reviews plus the frozen WRRU controls. Publish all differences, coverage and the Delivery verdict before further fitting. |

## What landed

| Capability | Evidence | Remaining limit |
|---|---|---|
| Directed token order and sentence membership | [#256](https://github.com/chrishayuk/qlm/pull/256), [#260](https://github.com/chrishayuk/qlm/pull/260), [#263](https://github.com/chrishayuk/qlm/pull/263) | Numeric frames and some slot consumers still use allocation order. |
| Versioned identities and dependencies | [#235](https://github.com/chrishayuk/qlm/pull/235), [#252](https://github.com/chrishayuk/qlm/pull/252), [#262](https://github.com/chrishayuk/qlm/pull/262) | Unresolved uses and adoption after edits need stronger validation. |
| Shared text encoding and explicit refusals | [#261](https://github.com/chrishayuk/qlm/pull/261), [#264](https://github.com/chrishayuk/qlm/pull/264) | Five of 300 SVAMP prompts exceed the frozen spelling alphabet. |
| Lossless source round-trip | [#266](https://github.com/chrishayuk/qlm/pull/266) | The standalone probe has no influence on predictions. |
| Native relational acquisition | [#265](https://github.com/chrishayuk/qlm/pull/265) | The 64-story result used an empirical F0 prior. F1 composition was tested separately on synthetic data. |

## Lexical and acquisition gates

1. **Preserve unfamiliar words.** Both pretrained F1 vocabularies lack `plum` in
   32 of the 64 original stories. Keep the input unchanged. Use the same Rust
   text contract during acquisition and inference. Attach original UTF-8 to
   occurrences in the session's single document. Distinguish two new names and
   a repeated name through prediction, copy, correction, undo, replay and reload.
   Include casing, whitespace, Unicode and the five refused prompts. Keep the
   statistical prior separate from the identity of each occurrence.
2. **Acquire on both pretrained checkpoints.** Pin N0a-r2x and N0a-r2xc.
   Verify the parent hashes, preserve the exact-memory contexts including END,
   and record any change to vocabulary or prior. Fit only on the original 64
   stories. Save each child, exit, and run the ordinary engine without the
   training corpus, ledger or evaluator. Report coverage, pairwise wins, full
   vocabulary accuracy, causal reversals and exact restoration separately.
3. **Measure retention.** Compare parent, vocabulary-expanded parent and child
   on the same frozen language positions. Report known-word bits, coverage,
   refusals, changed predictions, cost and memory. Disclose truncation at the
   64-token limit. Quantify both the cost of expansion and the effect of the
   acquired read. A decline is a result to investigate.
4. **Test transfer.** Prepare TRANSFER-001-P independently. Before fitting,
   review the protocol and seal inputs and evaluation data. Compare inherited
   acquisition with matched scratch runs at equal budgets, including the
   control that removes inherited relational knowledge. Report sample
   efficiency and negative transfer. The exposed development stories cannot
   establish generalisation.

## CLI and Workbench

Keep [CLI](docs/CLI.md) and [Workbench](docs/WORKBENCH.md) evaluations comparable.
Record the loaded checkpoint ID, engine revision, input mode and prediction
budget in both. Verify the same prefix against a compatible worker before
comparing distributions, link edits and replay. Track coverage and refusals
alongside each result. Keep preview checkpoints pinned to their original
workers until independently qualified replacements are available.

## Before native-0b

Keep the four [occurrence-read debts](docs/architecture/status.md#occurrence-and-sequence-audit)
visible through every stage. Activation and veto use lexical equality. Endpoint
maximum needs a held-out comparison with sum and noisy-or. Dense successor copy
and occurrence addressing overlap. Full node relabelling remains untested.

Semantic admission also requires versioned slots and identity in format 3,
validation of identity pins and holders during reconstruction adoption, and
a frozen evaluation population. The full replay comparator already checks graph
edges. Adoption after a change has a narrower authority filter.

At every major integration run the [three independent reviews](docs/architecture/guardian.md#major-integration-review)
and the [graph-dependence benchmark](bench/graph-dependence-001/).
Record signed changes in loss, direction, unaffected controls and missing
coverage. Publish the exact revision and separate the guardian verdict from
Delivery acceptance. No model promotion follows automatically from a merge.
