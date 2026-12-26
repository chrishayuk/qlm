# Checkpoint sections for the ported mechanisms

> This guide covers format 2. See the [format-3 contract](architecture/del4-native-format.md). For the format-3 research read, see [native occurrence acquisition](architecture/occurrence-acquisition.md).

The exact memory, its mixture, the slot memory and the open vocabulary
(`qlm-block` modules `exact`, `mix`, `slots`, `spell`) are data plus parameters. This
note describes how a checkpoint carries them (`qlm_block::sections`, `qlm-format` version 2), and
with them the numeric read and its policy, the composition, the capability library, a fitted
capability address and the model sections.

## Principles

- **Optional.** A checkpoint without sections is unchanged: same files, same format version (1),
  same checkpoint id, and it opens and runs as before.
- **Refused, not ignored.** Every section is `config.<name>` with `"version": 1` and a feature in
  `config.requires`. A section and its feature come together; either without the other is an
  error. An engine without the feature refuses the checkpoint (`Checkpoint::check_requires`).
  A caller that cannot run what the checkpoint carries refuses it too: `Model::from_checkpoint`
  (the base model, its model sections applied) refuses a checkpoint with composition sections
  rather than run the base alone, and so do `qlm block` / `qlm story` and `qlm.BlockModel`. The
  composed session loads its base explicitly (`Model::from_checkpoint_base_only`, which
  `qlm.load(path)` uses, exposing the sections beside it); `qlm block --base-only` and
  `qlm.BlockModel(path, base_only=True)` run the base model alone and say so.
- **Exact data.** Integer data (context keys, token ids, counts of the exact memory, masks,
  classes) are integer arrays. Reals in the manifest are decimal strings (Rust's shortest
  round-trip form), because hashed manifests hold no floats.
- **Deterministic.** Tables that live in hash maps are written sorted. The id is the hash of the
  manifest without its creation time (tested: creation time and insertion order do not change
  it). The manifest includes the provenance, and with it `provenance.engine_revision` (the build
  that wrote the checkpoint), so the same content written by two engine builds gets two
  different ids. Equal ids imply equal checkpoints; equal checkpoint content does not imply
  equal ids.
- **Provenance per section.** `provenance.sections.<name>` records the writer, the sources
  (path and sha256) and the engine revision. `provenance.sections_base` is the id of the
  checkpoint the sections were added to. The base's own provenance is kept.

## Format version 2 (`qlm-format`)

Version 2 adds integer arrays: `|u1`, `<u2`, `<u4`, `<u8`, `<i8`. Each is written as `np.save`
writes it (the bytes are pinned against numpy in `qlm-format/tests/typed.rs`), and every array's
manifest entry gives its dtype. `write` (float64 only) still writes version 1. `write_typed`
writes version 2 only when integer arrays are present. The reader opens both versions, and an
engine that knows only version 1 refuses version 2 by its version number.

## What the container refuses

Each is a named error, on opening or writing (`qlm-format`, `qlm_block::model::load`):
- a vocabulary whose number of lines is not its stated size, or a word containing a line end or a carriage return;
- an array name that is not a plain file name, or two that differ only in case (some disks keep them as one file);
- base model arrays that are not finite, or an embedding table without its two special rows;
- a version 1 key-value memory without a key, a positive budget and a positive temperature;
- `config.bands` with an entry that is not a whole number.

A write goes to its own partial directory, removed if the write fails. One left by a killed process is neither used nor removed, and does
not block a later write.

## Sections

All arrays cover the checkpoint's V + 1 outcomes (vocabulary and END), and the loader checks this.

| section | feature | config | arrays |
|---|---|---|---|
| `exact_memory` | `exact-memory/1` | vocab, order N, key_bits, discount, floor | `exact_memory_{ctx,next,count}_{k}` (`<u8`, `<u4`, `<u4`), k = 1..N, sorted by (ctx, next) |
| `mixture` | `mixture/1` | `exact`: `log_linear` (k_base, w, floor) or `linear` (floor, gate bias, coefficients, features `log_total:L` / `log_types:L`); `mask_terms`: g_unseen, g_seen, after_end | `mixture_mask_{i}` (`\|u1`) |
| `slots` | `slots/1` | vocab, end, recency, rho, carry, consume; `read`: `learned` (context, a, b, n_classes, post_k, beta) or `boost` (gamma) | `slots_slot_of` (`<u4`), `slots_value`, `slots_addressable` (`\|u1`); learned: `slots_{n,hit,lam}_keys` (`<i8` [R, C]) with `slots_{n,hit,lam}` (`<f8`), `slots_class_keys` (`<i8` [R, C+1], last column the condition, -1 = none) with `slots_class` (`<u4`) and `slots_class_count`, `slots_post_keys` with `slots_post_next` (`<u4`) and `slots_post_count` |
| `spell` | `spell/1` | base (V + 1), unk, alphabet, fallback, order, lam, half, beta, max_len, text | `spell_context` (`<u2` [C, order-1], begin-of-word 65535, zero-padded), `spell_context_len` (`\|u1`), `spell_counts` (`<f8` [C, n_sym]) |
| `numeric_read` | `numeric-read/2` (section version 2, with an explicit `end_prior`; `numeric-read/1`, section version 1 without it, is read only for older checkpoints) | `read` (the numeric read's settings, `NumericReadConfig`'s JSON form), `lexicon` (number words, scales, delimiters, frame labels; values as qlm-alu text), `value_gate` and, optionally, `boolean`: `gate`, `comparison` (rows, dim, tau), `answers` (answers, statuses, smoothing). A gate: a, b, s, width, coarse_len, min_lam, `pool_base` (its word pool starts with that many checkpoint words) and `pool_extra` | `numeric_read_{value,bool}_gate_{keys,n,hit}` (`<u8`, `<u4`, `<u4`, fine counts; the coarse ones are summed on load), `numeric_read_comparison_rows` (`<f8` [R, D], as used), `numeric_read_comparison_content` (`\|u1`), `numeric_read_answer_counts` (`<f8` [statuses, answers]) |
| `read_policy` | `read-policy/1` | `name` (the policy it is registered under), `description` (what the parameters mean: no reals), `params` [{name, shape}] | `read_policy_{name}` (`<f8`) |
| `read_templates` | `read-templates/1` | `params` (which `read_policy` parameters hold the scorer's `theta`, `dense`, `word_classes`, `word_vectors`), `templates` (the feature templates, word lists and windows: `quantity::scorer::Templates`' JSON form) | none |
| `capabilities` | `capabilities/1` | the model's capability library, the canonical store form of `qlm_program::capability::json`: `capabilities` {ID: {frame, nodes, dependencies, interface}} (no reals; part of the manifest, so of the checkpoint id); optionally `provenance` {ID: {mode, composed_from, template, constants, verification}}, the promotion provenance of promoted capabilities | none |
| `capability_address` | `capability-address/1` | `address`: a fitted `CapabilityAddress` in its JSON form (version, semantics, families, smoothing as a decimal string, capabilities, counts, and its content `id`, required) | none |
| `composition` | `composition/1` | stages, innermost first (`exact_memory`, `mask_terms`, `slots`, `spell`, `numeric_read`); optionally `exact_prefix` (ids the exact memory's history starts with) and `slot_rules` (topic, pronouns, label, question: the slot stage's decision rules) | none |

Rules checked on load and on write:
- An exact memory section and `mixture.exact` come together.
- `sections::replace` (Python: `write_sections(parent, ..., replace=True, label=None)`) writes a copy of a checkpoint
  with the given sections in place of its own, or added. Every other array, config value and provenance entry is the
  parent's, unchanged; `provenance.parents` gains the parent's id and which sections were replaced or added.
- `composition` lists each present stage exactly once and no absent one.
- `spell` is the outermost stage over the base vocabulary, because it extends the vocabulary; only
  `numeric_read` (a stage above the open vocabulary) follows it, and it needs `spell`.
- `exact_prefix` needs the exact memory, `slot_rules` the slots section, `read_policy` the
  numeric read, `read_templates` the `read_policy`; token ids are inside the vocabulary.
- `capabilities` is checked whole: every entry has the content id it is stored under and finds its
  dependencies (a tampered capability is refused); it is not empty. The numeric read's optional
  `read.capabilities` list (`[{"id", "name", "domain", "work", "store_bits"}]`, in enumeration order after
  the ALU operations) names capabilities of this library; an unknown id, or any id without the section, is
  refused. Without the list the numeric read is the ALU's only, as before.
- `capabilities.provenance` (optional) holds, by content id, the provenance of promoted capabilities
  (`qlm_synth::compose::json::provenance_json`: `{"mode", "composed_from": [ID], "template": ID, "constants":
  ID, "verification": {"kind", "cases", "domain", "case_set", "work"}}`). It sits OUTSIDE the `capabilities`
  map, so no content id changes (the checkpoint id covers it, as all of the manifest). Each record is checked:
  exactly those fields, its capability in the library, the ids of `composed_from` among that capability's
  dependencies; an empty map is refused. `template` is relative to the constants (a template id hashes a
  constant by its index), so `constants`, the hash of the constant values, is part of the record. A
  checkpoint without the field loads exactly as before; an engine that predates it refuses the field
  (unknown field) instead of dropping it. Python: `qlm.load(path).capabilities.provenance(id)`;
  `qlm.write_sections(..., capabilities=library)` writes the records the library holds.
- `capability_address` holds one fitted capability address; its content id is required and verified on
  load (a tampered or id-less table is refused). It needs the `capabilities` section, and every capability
  it names is in that library. Rust: `Sections::capability_address`; Python:
  `qlm.load(path).capability_address`, written by `qlm.write_sections(..., capability_address=table)`.
- `capabilities` is not a stage: a composed session writes one Capability node per capability into its
  document graph (`qlm_block::ModelLibrary`). The base model does not read it, so `Model::from_checkpoint`
  refuses a checkpoint with it, as for the composition sections; likewise `capability_address`.

`spell.text` names the text layer the ids were made with. The engine implements `sentences/1`
(`qlm_block::spell::TextLayer`, bound as `qlm.block.TextLayer`) and refuses any other.

### Model sections

Four sections hold parts of the base model itself (`qlm_block::sections::model`). Unlike the
composition sections, `Model::from_checkpoint` reads them: the checkpoint's model is the base
model with them applied, in this order, exactly as `with_readout`, `with_story_read`,
`with_interaction` and `with_story_params` compose it in memory. They are float64 only (a
checkpoint with only model sections stays format version 1) and are not composition stages.

| section | feature | config | arrays |
|---|---|---|---|
| `readout_refit` | `readout-refit/1` | din, vocab (V1) | `readout_refit_w` [din + 1, V1]; replaces the base's `w`, which stays in the checkpoint |
| `story_read` | `story-read/1` | window, d, din, rank, rows (V + 2), distance | `story_read_values` [rows, d], `_q` [din, rank], `_k` [d, rank]; with distance: `_value_maps` [window, d, d], `_query_bias` [din, window], `_bias` [window] |
| `interaction` | `interaction/1` | din, rank, dout, at | `interaction_mu`, `_sd` [din], `_p`, `_r` [din, rank], `_o` [rank, dout] |
| `story_params` | `story-params/1` | the five story coefficients (decimal strings) | none; replaces `config.story.params`, which stays |

The writer refuses model sections that do not fit the base's model (it builds the model and
applies them before writing); the loader refuses the same, and distance arrays without
`"distance": true`. A checkpoint without them loads exactly as before.

### Dependency manifest

`provenance.dependencies` (optional) is the frozen manifest of every file a checkpoint was made
from: a list of `{"path", "sha256"}`, sorted by path, paths unique, sha256 64 lowercase hex
digits. Provenance is part of the hashed manifest, so the checkpoint id changes when any
dependency changes (tested: independent of the order given, different for a different sha256).

**The slot decisions.** The slots section holds the memory's data, not the caller's decisions (the
subject and focus of a span, whether it writes, the condition token). In a composition those are
the engine's generic rules (`compose::SlotRules`), whose settings (pronoun, label and question ids,
the topic flag) are the composition section's `slot_rules`.

### A complete composition

**Transitional.** The composition as implemented (`qlm_block::compose`: a fixed list of stage
kinds, each with its own per-mechanism session, run in the configured order) is a transitional
implementation. The graph-native convergence will replace it with the stages as steps of the
engine's own cycle, qualified with parity against it (see DESIGN.md's status of the
architecture).

With `exact_prefix`, `slot_rules` and the stages it lists, the sections describe a whole
composition: `Composition::from_sections(sections, &vocab)` builds it, and
`Composition::to_sections(&vocab, text)` gives the sections that persist one (one configuration,
`ComposeConfig`, and one mask term, `MaskTerm`, serve both; the mask evidence stage runs the
mixture section's `MaskTerm`). The base model is the checkpoint's model, its model sections
applied (loaded with `Model::from_checkpoint_base_only`). Supported: the exact memory mixed log-linearly, one mask term, the slots with the learned
read, the open vocabulary, the numeric read; refused otherwise (span copy, a linear mixture, the
slot boost, a slot stage without rules, no open vocabulary).

The numeric read's derivations are scored by the checkpoint's policy. The `read_policy` section
stores its parameters and a description. With a `read_templates` section the engine computes the
policy itself (`quantity::scorer`): the templates say which facts of a derivation make a feature,
and the checkpoint needs no code. Without templates, an otherwise readable
legacy numeric section remains available for inspection. Both Python session
constructors refuse to start that read. Supply a checkpoint with native templates.
The `read_policy=` callback argument and registration API have been removed.
Pass `admission` and `allowance` by keyword. No callback can change the meaning
of a checkpoint during reconstruction.

For a local parity check use an existing template-bearing format 1 or 2
migration fixture and a fresh scratch directory. Compile
`bench/compose/without_templates.rs` against the matching release
`qlm_format` library. Run it with the source checkpoint and a new output path.
It verifies that the negative fixture retains the array and vocabulary manifest.
Run `python python/tests/native_session_policy.py QLM NEGATIVE SOURCE` with
the extension and CLI from the same source. This checks rejection, all finite
log-probability bits, exactly the same masked positions, greedy IDs and replay.
The Rust comparison override `Composition::session_with` is restricted to
the crate's test feature. `ComposedSession::with_numeric` is internal.
Use `Composition::try_session` with the model's own scorer. It reports
`NumericConfigError::MissingDerivationPolicy` for a policy without templates.
Python raises `qlm._engine.MissingDerivationPolicy`, a ValueError subtype.

## Using them

- **Rust.** `Sections::from_checkpoint(&ck)` reads the sections (`Sections::model` the model
  sections). `sections::write(&base, out, &sections, &provenance, &dependencies, created)` writes a
  new checkpoint: the base plus the sections. The base model (`Model`) applies the model sections
  and accepts the other features without reading them.
- **Python.**
  - `qlm.write_sections(...)` writes sections (model sections: `readout_refit=`, `story_read=`,
    `interaction=`, `story_params=`; `dependencies=[{"path", "sha256"}]`), and
    `qlm.CheckpointSections(path)` reads them and builds the mechanisms (`exact_memory`,
    `exact_compose`, `mask_terms`,
    `story_read`, `interaction`, `readout_refit`, ...; `model_sections`, `dependencies`).
  - `qlm.load(path)` opens and verifies the checkpoint once (`qlm.open_checkpoint`): `model.engine`
    has the model sections applied, and `model.sections` is set when the checkpoint has any.
    `model.capabilities` is the checkpoint's capability library (a `qlm.capabilities.Library`, every id
    verified, with the promotion provenance the section records), or None;
    `qlm.write_sections(..., capabilities=library)` writes it. `model.capability_address` is the
    checkpoint's fitted capability address, or None; `qlm.write_sections(..., capability_address=table)`
    writes it.
  - `qlm.write_sections(base, out, created, compose=composition, read_policy={...}, ...)` persists
    a whole `qlm.Composition` (and a named policy's parameters, with `read_templates={...}` its templates); `CheckpointSections.composed()`
    builds it back, `CheckpointSections.read_policy()` returns the policy's parameters.
  - `model.session()` runs the checkpoint's whole composition: `push_text`, `generate`,
    `score_text`, `next_log_probs`, and `trace()`, the account of each value the numeric read
    emitted (the frame and its records, the gate's λ, the posterior, every derivation with its
    probability, the most probable derivation of the value as a tree).
  - `model.encode(text)` / `model.decode(ids)` are the engine's text layer `sentences/1`
    (`model.text`, from the verified open `qlm.block.open_model`). With a spell
    section the vocabulary is open (unknown words spelled). Without one it is closed: unknown
    words are `<unk>` (refused if the vocabulary has none), as the research `CandidateBackend`.
- **Historical section fixtures.** After `make sections-nr7`, run `make sections`
  with the same `NR7_OUT`. The [Rust projector](../bench/compose/section_fixtures.rs)
  checks the pinned native checkpoint ID, keeps the dv3 base and selects
  the stage lists for `ov-engine`, `learned_em`, `learned_consume` and
  `ov-st-mix4em`. The consume fixture enables consumption and omits the EM
  overrides. Every retained array is checked against the parent on reload.
  These fixtures use the explicit historical slot contract and are for
  testing only. The original checkpoints stay unchanged.

  `make parity-arch` and `make parity-sections` compare the composed
  sessions with the isolated research backends. Set `SECTION_FIXTURES`
  to the same fresh directory for all three targets. The comparison
  reports literal `<unk>` refusals separately from supported text.
  Historical character training types retain their original ranking and
  use the research alphabet's explicit fallback in the test corpus only.
  The native encoder still refuses unsupported input.
- **nr7-em reference parity.** The frozen 040e2a43 model predates slot
  limits, identity declarations and templates. Keep it unchanged. The
  Rust example [nr7_fixture](../bench/compose/nr7_fixture.rs) verifies the
  parent IDs and the SHA-256 of the archived R17 template declaration.
  It writes a policy-only negative control (ab75cba8), a native fixture
  (d6a69d3d), and a separate reference (97cd2d6f). The first two retain
  all 91 original arrays and vocabulary. The last uses the independently
  archived templates and four matching read-policy arrays of 5e915588.
  Six of that archive's other arrays differ, so the reference runs its
  stages over the independently loaded research base. The candidate uses
  its own base. The separate nr7 research test compares to lamdev directly.

**PR base reproduction for #334.** The fixture writer first landed in
7493e987. A separate build used the clean PR base
`87bd557be746c278e4b61f58d7b84712a561f355`. The writer source from
12f372ef (SHA-256 `2f963e6af276e6272537633c418bbc230dedc94d7d08de02957836696206408e`)
was the only file taken from the child. From the base checkout,
`cargo build --locked -j 1 -p qlm-block --lib --message-format=json`
provided the rlib paths for qlm_block, qlm_format, sha2 and serde_json.
Compile the writer with `rustc --edition=2021`, one `--extern name=path`
per library and `-L dependency=TARGET/debug/deps` in that base build.
Run the resulting executable with the frozen nr7-em directory,
`r17/templates.json`, `selfcontained-15facb9/ckpt` and a fresh output
directory. A recursive byte comparison (`diff -qr`) against the three
earlier fixture trees found no differences.

| Directory | Checkpoint ID reproduced using the PR base |
|---|---|
| policy-only | `ab75cba859705b104f7ca68f6e27cd4a37e3adb233bc580b5439e669bba47f90` |
| native | `d6a69d3d9467c992fb83962a77631a0d11ec16382ee350483e1370964455cd47` |
| reference | `97cd2d6fe5d2875a3fea694fba893750c955faa432d49b9270dc5aabb9bec2c3` |

This verifies fixture production. Archived execution parity covers
16,182 open positions and 80 greedy continuations, with historical IDs
for 46 unsupported encoding calls. The 1,634 arithmetic positions in
the older 17,816-position report were excluded from this check.

Run these commands with a new output directory. The archive input is the
engine-readiness-2026-12-12 directory containing both r17/templates.json
and selfcontained-15facb9/ckpt. The qualification harness uses the same
Rust example and accepts QUALIFY_NR7_ARCHIVE for this directory.

```sh
make sections-nr7 ARCH="$QLM_ARCH" NR7_ARCHIVE="$archive" NR7_OUT="$out"
make parity-checkpoint ARCH="$QLM_ARCH" NR7_OUT="$out"
QLM_NR7_NATIVE="$out/native" QEXP_LOG=- .venv/bin/python python/tests/test_compose_nr7.py
```

All three fixtures declare one lexical Entity per word and 64 versions.
A separate 16-version diagnostic (746981a0) refused TinyStories with
`slot version budget 16 exhausted: every occurrence of 440/31 is required`.
The 64-version panel starts from scratch at the same limit in both arms.
There is no runtime retry, hidden default or equivalence claim at 16.
Score historical IDs even when the current text layer rejects the raw
string. Check exact IDs for representable text and report the refusals.
The isolated process must run without reading any research source.

The span copy section (`span_copy`, `span-copy/1`) was retired on 14 Dec 2026: no checkpoint used it, and an engine
from then on refuses it as an unknown feature. The last engine that reads it is tagged `archive/span-copy-2026-12-14`.

## Slot and value reads

Use `Composition::session` or a complete checkpoint with
`qlm.load(path).session(n)`. The document supplies slot rules, versions,
the numeric offer, sign continuation and posterior. The session exposes
`slot_state()` and `trace()` in Python. Caller-supplied focus, decisions
and external base rows are no longer an inference interface.

Rust callers inspecting a document use `SlotView::of(graph)`.
`SlotView::weights` returns a Result. A successful empty result means
no evidence. Propagate an ambiguous or over-budget read to the caller.
The separate `SlotMemory` clock, `SlotSession`, `ValueReadSession`
and the Python section factory `slot_session` were removed.

The Rust `ReadTables::mix` entry point for caller-supplied weights has
been removed. Use the slot stage of a composed session to predict from
the current document. `ReadTables::lam` and Python `SlotTables.lam`
still inspect a checkpoint observation. The section format and the
identity inputs are unchanged. See the [compiled rate table](architecture/selection.md#counted-weights-and-the-slot-decision).

For historical section writers, use
`qlm.block.SlotData(slot_of, value, addressable, end, recency=recency, rho=rho, carry=carry, consume=consume, tables=tables)`.
Version limits and identity policy belong in the composition's rules.
The fixed boost remains readable as section data. The composed session
requires learned tables. The last standalone implementation is at
`345a495e`. Its boost predictions are a test reference only.

The historical fixtures described above require the local
research archive. Missing inputs, internal skips and incomplete verdicts in
the slot, spelling, section and numeric suites fail full qualification.

## Inspecting copy evidence in Rust

`CopyRead::reading` returns `Result<Option<Reading>, occurrence::ReadError>`.
For `ReadError::Graph(StateError::OccurrenceNotPrepared)`, prepare the
current graph with `Graph::prepare_runs` and the required depth before
retrying. The composed cycle already does this. Treat `StateError::Malformed`
as corruption. Only explicit preparation can replace damaged derived pins
after validating the source order and storage limits. Inspection cannot
repair the graph.

## Spelling in a composed session

The standalone Rust and Python spelling sessions and the section factory
have been removed. A caller that previously supplied a base row must load
a complete composition with spelling enabled. In Rust use
`Composition::session`. In Python use `qlm.load(path).session(n)` or
`sections.composed().session(model.engine, n)`. The session supplies the
key, records reads and can replay partial words. Only EOW advances the
base with the unknown id and the completed spelling.

* The caller's document limit counts accepted extended ids, including
  SPELL, each character and EOW. Refused ids consume no space.
* `max_len` bounds a single generated word.
* `max_words` bounds completed spelled occurrences, including repeats.
  Zero refuses SPELL. An absent field adds no separate word cap.

For existing Python section writers, construct
`qlm.block.SpellData(vocab, ngram, lam=lam, half=half, beta=beta, max_len=max_len)`.
This immutable object holds parameters only. Pass it to `write_sections`
with the separate `spell_max_words` argument. The document limit belongs
to the session and is never serialized. The parameter writer remains
[transitional](architecture/python-debt.md#py-07-after-the-drivers-deletion).
