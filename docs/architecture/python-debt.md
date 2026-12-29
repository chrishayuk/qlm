# Python dependency register

Baseline 19 December 2026. The [source audit](native-acquisition.md) pins the engine and
pretraining revisions. Count one responsibility per open ID, regardless of files, sites,
experiments or languages wrapping the call. **8 open, 0 retired** across the active
native acquisition path (seven) and the legacy callable policy (one). None is permission
to use that path in a new candidate. Acquisition convergence owns every row. The guardian
verifies the deletion diff and independent test. Remove a row only after the Rust replacement
and caller deletion land together. Preserve the history in Git. New findings reopen the
assessment explicitly. Do not trade one debt item for a different one.

## Incremental session migration

The sentence and story bindings reject the retired array path. Call
`BlockModel.session(max_tokens=n)` for a sentence. The captured array
traces of bc and fr from 5cd4f92d left `python/tests/test_token_graph.py`
with those checkpoints (27 Dec 2026). Rust
owns both reads and resource enforcement. No acquisition ID changes.

## Historical qualification inputs

Deleted on 29 Dec 2026 with everything that only they called: the comparisons on nr7-em and the ov-* fixtures, the Rust
programs that wrote those fixtures, and the Python numeric parameters (`QuantityLexicon`, `QuantityState`, `derive`,
`Derivations`, `Capability`, `CountedGate`, `Comparison`, `AnswerTable`, `AddressTable`, `Gate`, `mix_linear`,
`mix_log_linear`, and the `numeric_read` and `numeric_address` arguments of `write_sections`). This engine refuses those
checkpoints, and no format 3 checkpoint may hold a numeric read. Revision `4e8b2ec7` runs them. PY-07 stays open.

## PY-07 after the drivers' deletion

23 Dec 2026 candidate. Removed the standalone Python `SpellSession`
and `CheckpointSections.spell_session`. Inference now requires the
composed model. The immutable `qlm.block.SpellData` carries the existing
writer inputs without a document or prediction methods. Both writer
routes below remain open under PY-07.

The follow-up removes `SlotSession`, `slot_session` and
`ValueReadSession`. Existing writers take immutable `qlm.block.SlotData`.
The Python comparisons now ask the composed checkpoint for each row.
The research backend supplies comparison measurements only. Historical
slot boost arithmetic remains a test-only reference in Rust. Neither
parameter provenance nor callback debt is closed by this removal.


`qlm fit` constructs, validates, writes and reopens the base model from one declared request
([command](../CLI.md#fit-a-base-model)). The two drivers in python/research/del4_native_1, their tests and the corpus
bindings only they called are deleted. **The responsibility stays open**, with two routes identified in #322.
`qlm.block.write_sections` with `native=` still takes arrays, configuration, policies, provenance and both identity
hashes from Python, and writes a format 3 checkpoint. Without `native=`, a caller can still supply learned
arrays, policies and compositions through `sections_write.rs`. Replacing sections on a native parent can write
an older format. Both routes belong to PY-07. Test the saved format and parameter provenance for each call.

Rust now records the entry point as `provenance.entry_point`: the command that fitted it, or
`qlm.block.write_sections`. No argument of the binding reaches it. It names a route and is no signature: someone who
edits files by hand can still write any name. Checkpoints made before it have none.

`sh scripts/fit-parity/run.sh` compares the command with the drivers at e324a565. On a bounded slice of the frozen
text they gave the same bytes for every array, the exact memory's tables included, and the same mixture weights. Both
sides call the same Rust kernels, so this shows that order and assembly agree. It is not independent evidence for the
numbers. The slice counts every word (`min_count` 1). A higher `min_count` is new behaviour that the drivers never had,
covered by unit tests only. The comparison on the whole frozen inputs has not been run.

The deletion leaves these open, with acquisition convergence as owner:

* the comparison with the historical SciPy optimiser on identical frozen rows, with both objective differences
  relative to ftol times the loss, and parameter tolerances declared before the result is seen;
* the measured cost of a whole fit, all gradients and both dense mixture rows for each position included;
* the held-out comparison of document-reset counts with and without the END prefix, at fixed base, mixture weights,
  order, floor and discount. Report the first token and positions two to four apart from the rest.

## Integrated replacements awaiting retirement review at b18bc928

PY-01 to PY-06 have replacements on main and remain open. PY-08 awaits independent review of the registry removal.
The drivers these six rows name no longer exist. scripts/architecture/python_boundary.py accepts a later ledger-only
retirement only while the drivers are present and unchanged on both sides, so it will refuse these rows until it can
read the evidence from history (P2 in the [status register](status.md)).
[Engine #246](https://github.com/chrishayuk/qlm/pull/246) and
[caller deletion #247](https://github.com/chrishayuk/qlm/pull/247) move live pre-push
observations and history (PY-03, PY-05) and local optimisation (PY-04, PY-06) to Rust.
[#250](https://github.com/chrishayuk/qlm/pull/250) shares the bounded line search.
Keep historical controls such as control_x.py isolated from fitting.

[#249](https://github.com/chrishayuk/qlm/pull/249) brings the supported drivers alongside
the engine and supplies Rust vocabulary, encoding and document preparation (PY-01, PY-02).
It builds on population integrity (#243), document counting (#244) and caller migration
(#245). Verify adoption and caller deletion together on the integrated revision.
The corpus dry run counted 14,692 documents, 398,216 readout targets, 24,895 mixture fit
targets and 24,999 validation targets. Quality and peak resource use remain unmeasured.
Independent review of PY-08 and causal qualification of native-0b remain outstanding.

### Duplicate drivers pending adoption (PY-01 through PY-06)

Acquisition convergence owns the duplicate until the guardian verifies
retirement. The supported pair came to main through #249 and was deleted with the `qlm fit` change. Freeze the copies
of fit_n0a.py and fit_n0a_x.py on pretraining/del4-native-1 and the #247 stack, including
the Python grouping and verification in story_files.py and integrity.py. Preserve the old
revisions for reproducibility. No new fits or backports on those copies.

Exit test after adoption: close superseded driver PRs or remove those entry points from
active branches. Verify that supported commands, CI and docs use only `qlm fit` and that a
clean checkout passes its `--plan` check without a research worktree. Keep all six IDs open
until the deletion and acceptance checks above pass.

## Baseline responsibilities

| ID | Python authority and use | Required deletion and proof |
|---|---|---|
| PY-01 | fit_n0a.vocabulary, encode. Counts, frequency and lexical tie order, unknown mapping | Rust corpus vocabulary and encoding. Verify byte order, unknowns and deterministic tie breaks. |
| PY-02 | fit_n0a.load_population, with_end, fit_n0a_x.documents, memory_stream and take_positions (training row selection). Identity, grouping, sentence and context boundaries | One Rust document input contract with typed atomic refusal. Verify digest, cardinality, order, split disjointness, END and window resets. Keep curation external. |
| PY-03 | Both fit drivers call BlockModel.states. Rust executes the array route chosen by Python | Remove both calls and scratch checkpoint dependency. Read live graph states before each observation. Prove occurrence, target and state parity against direct production reads. |
| PY-04 | fit_n0a.fit_readout. SciPy chooses steps and stopping, Rust computes penalised NLL and gradient | Rust bounded optimiser over the existing objective. Test gradients, deterministic replay, limits and non-convergence. |
| PY-05 | fit_n0a_x.tables rebuilds history and calls dist beside the model | Observe the ordinary composed read on the same graph. Verify all positions, prefix, END, document reset, edits and replay with no private history. |
| PY-06 | fit_n0a_x.objective, fit_mixture. NumPy softmax, mean loss, two gradients and SciPy search | Rust local objective over shared reduction and bounded optimisation. Compare values and finite differences against isolated references. No credit through the frozen base. |
| PY-07 | Python can supply learned parameters through both modes of `qlm.block.write_sections`, including replacement on a native parent. | Delete both parameter-writing routes and migrate callers to Rust fits. Reject format downgrade, preserve Rust writer tests and verify provenance across reload. |
| PY-08 | The composed-session callback, registry and research session adapters were removed. See [native session checks](../SECTIONS.md). The isolated derive comparator still takes Python scores outside the composed model. | Replace live callable selection with engine data through Address and the cycle. Remove registry, callback route and dependent adapters. Refuse incompatible legacy inputs explicitly. |

## Scope of the count

* Embedding statistics, SVD, relevance, readout derivatives, exact counting and native
  serialisation are Rust kernels. The Python-dependent workflow around them is counted above.
  Existing Rust array and standalone session paths remain separate architectural debt.
* In pretraining, preflight, population0, amend_a1 and heldout_x1 curate inputs. Verify both
  hashes before amendment as well as consumption. control_r2 compares hashes. integrity
  compares array contents and provenance. control_x recomputes logits, context and log-linear
  normalization independently. Keep that reference exclusively under verification and keep
  it out of checkpoint writes. Its current 100-position comparison cannot qualify the fit.
* storybits_n0 maps vocabulary, intersects finite known rows and reports bits and perplexity.
  capown_n0 uses greedy decoding and task scoring. gen_n0 samples top-k with temperature
  and records ranks. econtrol_n0 compares twin session float bits. The archived measurement
  scripts compare timings and labels. These are evaluation only. Use Rust generation for
  any production output. Model.state in qlm/model.py concatenates supplied inspection
  vectors and top ranks displayed values. Neither may construct fit rows or live decisions.
* Legacy arch_candidate, arch_gates and arch_backend
  import masks, counts, embeddings and policies for historical comparisons. Keep frozen
  records apart from new model assembly. The historical Python runtime registry is tracked under PY-08 until reassessment.
* No mid-training branch was published in the inspected remote. In the local experiments
  archive, mid-math/unify-2026-12-15/acq-compose-001/acq_compose.py and
  cond6-bind/acquire_mean2_v2.py generate examples and call Rust synthesis. The latter
  verifies arithmetic with engine calls. rel-acquire-001/rverb2.py constructs events,
  smoothed counts and embedding centroids. mid-integrate-001/pol.py implements policy
  scoring and gradients and mid-select-001/select001.py partitions and pools candidates.
  These are historical experiments. No dependency on them was found in the native writers.
  Do not import their parameters or algorithms. ROLE-ADDRESS-001 contains design and
  acceptance documents. Production L1 remains open.

## Acceptance

On a machine without an interpreter, build the core and CLI, acquire vocabulary and fit from
prepared documents, compose and write a new checkpoint, validate, reopen, generate, inspect
and intervene on the live graph, save and reload an acquired program and observe its natural
selection. Verify matching evidence and independent witnesses before and after replay.
The Rust-only CI job exercises existing components. It does not certify that continuous
workflow. The syntax check catches specific regressions. Guardian review must inspect
callers, data lineage, new algorithms and any code outside the scanned directories.

### PY-08 proposed retirement

The former Python registry and PyReadPolicy used to let one caller select
a derivation scorer per frame. Both Python entry points now call
`Composition::session`, which requires the model's own TemplateScorer for
numeric reads. The isolated historical derivation tests and the Rust caller
interface remain separate review items. This change leaves the public
parameter writer (PY-07) and generic cycle callbacks (DB-71) open.

The model-level, low-level, positional and keyword callback refusals precede
any session transition. On the format-compatible DEL4 migration fixture
`df079e6c`, the two CLI runs matched byte for byte. Five public prompts matched
the extension on mask, all finite probabilities, greedy token and replay.
Omitting only the templates and their declarations in a scratch control
`cc66de3e` preserves the same vocabulary and arrays and refuses session
construction at both layers. Original `040e2a43` fails the earlier slot
max_versions check. No native parity claim is made for that package.
The historical research adapter hash changes are pinned individually in
the frozen-drift ledger. The external research source and model array hashes
are unchanged. The separate research comparisons have not been qualified.
