# DEL4 native checkpoint format 3

This describes the implementation at [59a4c6ef](https://github.com/chrishayuk/qlm/commit/59a4c6ef14251667fa3e6e6b4f2aeda2e002c836). It replaces the [pre-implementation proposal](https://github.com/chrishayuk/qlm/pull/233). The frozen format-2 package has a [separate guide](../SECTIONS.md).

## Required policies

The [format validator](../../crates/qlm-format/src/native.rs) requires exactly seven keys in `config.policies`.

```json
{"search":null,"versions":null,"identity":null,"commit":null,"reweight":null,"wake":null,"retention":null}
```

Each value can be an object or explicit null at the file layer. The [engine](../../crates/qlm-block/src/model/native_config.rs) currently refuses every non-null group with `UnreadPolicy`. An omitted key fails validation. The occurrence read carries its acquired rules in its own section. Its presence does not enable a general identity or retention policy.

## Accepted today, refused in format 3

The native config requires explicit `attention`, `memory_semantics` and `use_memory`. It rejects legacy `role` and `use_ffn`, the enabled memory stage, unknown required features and unsupported read content. The [read allow-list](../../crates/qlm-block/src/sections/mod.rs) contains `exact_memory`, `mixture`, `composition`, `occurrence_read`, `clause_read` and `selected_read`. It admits `capabilities` only for an occurrence read that names a [program](program-read.md) in it. Listing a read does not admit arbitrary combinations. The [occurrence specification](occurrence-acquisition.md) describes the bounded research composition.

The shared checkpoint checker applies these rules only to version 3. Older loading paths still exist. Retiring those paths and demonstrating typed rejection at each native entry point remain engine work. Keep historical comparisons on frozen binaries. Identity and versioned slot admission require their own controls before native-0b.

## Which entry point wrote it

`provenance.entry_point` is written by Rust: `qlm fit`, `qlm fit with a parent`, `qlm acquire`,
`program_read example` or `qlm.block.write_sections`. No caller supplies it. Every writer of sections stamps its own name, whatever wrote the
checkpoint it copies. A native copy keeps the parent's name in `provenance.parents`, under `recorded`. A checkpoint
without a name was written before the name existed, or holds a base model that the plain format writer wrote without
sections. Both load as before.

## Fitted by the command

[`qlm fit`](../CLI.md#fit-a-base-model) is the acquisition route for the base model with an exact memory. Three things
in its checkpoints need reading with care.

* **`provenance.hashes.population` covers the whole text the model saw.** It is the sha256 of the compact JSON array
  `[[role, manifest sha256], ...]` for the statistics, readout and held-out splits, in that order. Earlier native
  checkpoints recorded the sha256 of one population manifest there and named the held-out manifest elsewhere. The two
  kinds of digest cannot be compared, and equal text does not give equal values across them.
* **`provenance.model.request_sha256`** is the sha256 of the request file's bytes as read. A request with the same
  settings in another layout has another digest, and so gives another checkpoint id.
* **The exact memory counts more text than the readout is fitted on.** It counts every document of the statistics
  split and of the readout split, whole. `readout_fit.sentences` limits only the readout's rows. The memory's
  provenance says this in words, with the number of documents.

Fits made by engine 084099ee read the request with a parser that could miss the last digit. A declared mixture floor of
`1e-30` is recorded, and was used, as `9.999999999999999e-31` in those checkpoints. They load unchanged.

The request declares the model's shape. It declares no policy, because this format admits only null for each group.

A request with a `parent` replaces the exact memory and mixture of a native checkpoint, and the copy is native too.

* **`provenance.parents`** gains one entry with the parent's id and the sections replaced. The parent's own
  `engine_revision` and `hashes` move there, under `recorded`. The copy's top-level ones are this build's.
* **`provenance.hashes.population`** is the sha256 of the compact JSON object
  `{"heldout":[role, sha256],"parent":id,"text":[[role, sha256], ...]}`.
* **`provenance.model`** stays the parent's, because its arrays do.
* **Each replaced section** records `request_sha256`. The exact memory also records what each split held.

## Export without a base

[The native writer](../../crates/qlm-block/src/sections/native.rs) takes fitted model parts and sections. Preserve the model writer and source hashes. The format rejects provenance naming `sections_base` or `derived_from`. Record engine and population digests from the acquisition run. The writer computes the canonical config digest. Record the resulting checkpoint ID separately with all three digests.

To check admission without fitting, run these from the repository root.

```sh
cargo test --locked -p qlm-block --lib model::native_config::tests
cargo test --locked -p qlm-format --test native
```

Require missing keys, unread groups, unadmitted stages and altered provenance to fail. A successful file load alone says nothing about whether a role binding survives edits. See the [stability gates](../../ROADMAP.md) for replay and behavioural acceptance.
