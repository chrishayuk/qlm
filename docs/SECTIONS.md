# Checkpoint sections for the ported mechanisms

The exact memory, its mixture, the slot memory, the span copy channel and the open vocabulary
(`qlm-block` modules `exact`, `mix`, `slots`, `span_copy`, `spell`) are data plus parameters. This
note describes how a checkpoint carries them (`qlm_block::sections`, `qlm-format` version 2).

## Principles

- **Optional.** A checkpoint without sections is unchanged: same files, same format version (1),
  same checkpoint id, and it opens and runs as before.
- **Refused, not ignored.** Every section is `config.<name>` with `"version": 1` and a feature in
  `config.requires`. A section and its feature come together; either without the other is an
  error. An engine without the feature refuses the checkpoint (`Checkpoint::check_requires`).
- **Exact data.** Integer data (context keys, token ids, counts of the exact memory, masks,
  classes) are integer arrays. Reals in the manifest are decimal strings (Rust's shortest
  round-trip form), because hashed manifests hold no floats.
- **Deterministic.** Tables that live in hash maps are written sorted. The id depends on the
  content only (tested: creation time and insertion order do not change it).
- **Provenance per section.** `provenance.sections.<name>` records the writer, the sources
  (path and sha256) and the engine revision. `provenance.sections_base` is the id of the
  checkpoint the sections were added to. The base's own provenance is kept.

## Format version 2 (`qlm-format`)

Version 2 adds integer arrays: `|u1`, `<u2`, `<u4`, `<u8`, `<i8`. Each is written as `np.save`
writes it (the bytes are pinned against numpy in `qlm-format/tests/typed.rs`), and every array's
manifest entry gives its dtype. `write` (float64 only) still writes version 1. `write_typed`
writes version 2 only when integer arrays are present. The reader opens both versions, and an
engine that knows only version 1 refuses version 2 by its version number.

## Sections

All arrays cover the checkpoint's V + 1 outcomes (vocabulary and END), and the loader checks this.

| section | feature | config | arrays |
|---|---|---|---|
| `exact_memory` | `exact-memory/1` | vocab, order N, key_bits, discount, floor | `exact_memory_{ctx,next,count}_{k}` (`<u8`, `<u4`, `<u4`), k = 1..N, sorted by (ctx, next) |
| `mixture` | `mixture/1` | `exact`: `log_linear` (k_base, w, floor) or `linear` (floor, gate bias, coefficients, features `log_total:L` / `log_types:L`); `mask_terms`: g_unseen, g_seen, after_end | `mixture_mask_{i}` (`\|u1`) |
| `slots` | `slots/1` | vocab, end, recency, rho, carry, consume; `read`: `learned` (context, a, b, n_classes, post_k, beta) or `boost` (gamma) | `slots_slot_of` (`<u4`), `slots_value`, `slots_addressable` (`\|u1`); learned: `slots_{n,hit,lam}_keys` (`<i8` [R, C]) with `slots_{n,hit,lam}` (`<f8`), `slots_class_keys` (`<i8` [R, C+1], last column the condition, -1 = none) with `slots_class` (`<u4`) and `slots_class_count`, `slots_post_keys` with `slots_post_next` (`<u4`) and `slots_post_count` |
| `span_copy` | `span-copy/1` | vocab, end, hops, rho, recency, gate (`off` or `sharpness`: single, later_reads), gamma, gamma_hi, exclude_prefix, carry, apply | `span_copy_salience` (`<f8`), `span_copy_query`, `span_copy_skip` (`\|u1`) |
| `spell` | `spell/1` | base (V + 1), unk, alphabet, fallback, order, lam, half, beta, max_len, text | `spell_context` (`<u2` [C, order-1], begin-of-word 65535, zero-padded), `spell_context_len` (`\|u1`), `spell_counts` (`<f8` [C, n_sym]) |
| `composition` | `composition/1` | stages, innermost first (`exact_memory`, `mask_terms`, `slots`, `span_copy`, `spell`) | none |

Rules checked on load and on write:
- An exact memory section and `mixture.exact` come together.
- `composition` lists each present stage exactly once and no absent one.
- `spell` is the outermost stage, because it extends the vocabulary.

`spell.text` names the text layer the ids were made with. The Python package implements
`sentences/1` (`qlm.openvocab`) and refuses any other.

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

**What a section does not hold.** The caller's decisions stay with the caller and are not data of
the section: the subject and focus of a span, whether it writes, and the condition token. Their
research rules are recorded in the slots section's provenance only.

## Using them

- **Rust.** `Sections::from_checkpoint(&ck)` reads the sections (`Sections::model` the model
  sections). `sections::write(&base, out, &sections, &provenance, &dependencies, created)` writes a
  new checkpoint: the base plus the sections. The base model (`Model`) applies the model sections
  and accepts the other features without reading them.
- **Python.**
  - `qlm.write_sections(...)` writes sections (model sections: `readout_refit=`, `story_read=`,
    `interaction=`, `story_params=`; `dependencies=[{"path", "sha256"}]`), and
    `qlm.CheckpointSections(path)` reads them and builds the mechanisms (`exact_memory`,
    `exact_compose`, `mask_terms`, `slot_session`, `span_copy_session`, `spell_session`,
    `story_read`, `interaction`, `readout_refit`, ...; `model_sections`, `dependencies`).
  - `qlm.load(path)` opens and verifies the checkpoint once (`qlm.open_checkpoint`): `model.engine`
    has the model sections applied, and `model.sections` is set when the checkpoint has any.
  - `model.encode(text)` / `model.decode(ids)` are the text layer `sentences/1`. With a spell
    section the vocabulary is open (unknown words spelled). Without one it is closed: unknown
    words are `<unk>` (refused if the vocabulary has none), as the research `CandidateBackend`.
- **The frozen candidate.** `make sections` writes `ov-st-mix4em`'s sections onto its base
  checkpoint and compares every table with its research source. `make parity-sections` checks
  three things:
  - backward compatibility;
  - encode/decode against the research text layer;
  - the candidate composed from the sections against the research backend.

  The candidate's dv3 base composition (`dv3-ro100k-engine`: the refitted readout, the story
  read and the interaction block) is in its model sections, so `qlm.load` of the written
  checkpoint runs the base model with no research files; its 19-file dependency manifest records
  everything it was made from.
