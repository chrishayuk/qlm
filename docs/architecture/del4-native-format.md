# DEL4-native-1: checkpoint format 3 (engine preparation)

Status: **proposal, engine owner, 19 Dec.** Nothing has been fitted, and fitting waits until production identity and addressing qualify
(owner, 19 Dec). This page is the engine's part of the DEL4-native-1 preparation:
- the format;
- the policies a checkpoint must declare;
- what the loader stops accepting;
- the export path that needs no base.

Delivery's evaluation protocol is in `qlm-archive/experiments/DEL4/DEL4-native-1-evaluation/README.md`.

## Rules

1. **No inherited checkpoint.** A format-3 checkpoint is written from its fitted sections alone. There is no base, no
   `sections_base` and no carried-over arrays.
2. **Every policy is declared.** No key has a default in the loader. A missing key is a typed refusal that names the
   key. "None" is written as an explicit `null` where the contract allows it, never as an absent key.
3. **One version per section.** Format 3 has one schema for each section. The loader's branches for older section
   versions are not reachable from format 3, and they are deleted when format 2 loading is (below).
4. **Refuse, don't emulate.** A format 1 or 2 checkpoint loaded by a format-3 engine is refused with a typed error
   naming its version. B2Y and its gate checkpoints run on their frozen engines (owner, 19 Dec: no backwards
   compatibility in DEL4). A one-off offline migration tool is allowed. A runtime compatibility path is not.
5. **Provenance per section.** Each section records its writer, its sources (path and sha256) and its acquisition
   population hash. Acquisition is never fitted on a benchmark population, train splits included.
6. **Ablations are data.** An ablated arm is a checkpoint without the section, or with the section's declared null
   policy. It is never a flag in the engine.

## Required policies (no defaults)

| Policy | Today | Format 3 |
|---|---|---|
| `format_version` | absent → `VERSION` (`qlm-format/src/checkpoint.rs:200`) | required; absent is refused |
| Search budgets: `beam`, `max_branches`, `max_steps`, `max_work`, `max_expansions` | `max_expansions` is the constant `NUMERIC_READ_MAX_EXPANSIONS` (DB-20) | all declared per read; DB-20 constant deleted |
| Version budgets: `max_versions` per relation (C2) | required since #221 (`MISSING_MAX_VERSIONS`) | unchanged; joins the policy block |
| Identity: `max_referents` per mention (C3) | session-built | declared; renamed from the S2 working name at format 3 (ruled on #218) |
| Commitment: `commit_policy {tau, scope_depth}` (D3) | not yet in production | required wherever a read may commit; `scope_depth` is the depth E7's completeness is judged against |
| Reweighting: `reweight_policy {floor}` (#223) | supplied in tests | declared with the read that reweights |
| Wake: `wake_budget` (D4) | `Resumers` fields | declared; no cascading wakes (DB-23) |
| Retention: support and version retention (DB-25, C2) | partly declared | declared per kind; dependency-aware (#215) |
| `memory_semantics` | absent → 1 (`model/load.rs:231`) | required |
| `attention` | absent → `AttentionConfig::legacy(top)` (`model/load.rs:297`) | required |

## Accepted today, refused in format 3

| Key or behaviour | Site | Replaced by |
|---|---|---|
| `use_ffn` (legacy name of `use_memory`) | `model/load.rs:105-110` | `use_memory` only |
| `role` (singular, legacy of `roles`) | `model/load.rs:371-375, 467` | `roles` only |
| An absent `attention` (legacy attention from `top`) | `model/load.rs:297` | explicit `attention` |
| An absent `memory_semantics` (v1) | `model/load.rs:231` | explicit version |
| An all-zero interaction block (B2Y carries one) | `sections/interaction.rs` | no section (DB-19) |
| `readout_refit` (frozen-readout credit, transitional) | `sections/readout_refit.rs` | nothing new may add it (DB-21); omitted unless refitted natively |
| `readout_rows` versions below 4 (`exclude_recent` and `target_filter` absent → 0 and `All`) | `sections/readout_rows.rs:192-215` | one schema, both keys present (`null` allowed for the filter) |
| `capabilities` without `execution_contracts` (the library then runs without contracts) | `sections/mod.rs:343-351` | contracts are required when capabilities are present |
| An absent optional key meaning "none" (`after_end`, `max_words`, `columns`) | `sections/{mixture,spell,steps}.rs` | key present, value `null` |

Deleting format-2 loading removes every row above from the engine, not only from format 3. **It is a promotion
condition (owner, 19 Dec):** DEL4-native-1 is not promoted while the engine still loads format 2. The B2Y gate
checkpoints move to their frozen engines (built from the tag at which format 2 was last loadable), and the engine's
parity gates compare against those engines' outputs. Until that deletion lands, the format-2 path is a recorded
transitional exception (owner: engine; exit test: a format-2 checkpoint is refused with a typed error, and no
format-2 branch remains in `model/load.rs` or `sections/`).

## Read sections admitted

Format 3 admits a read section only by name, through an allow-list (`sections::NATIVE_READS`), with its content checked.
Every other section is refused as `UnwiredRead`. Each further name added to the list is reviewed against DEL4
condition 3 (one addressing and selection framework).

| Section | Feature | Content admitted | Since |
|---|---|---|---|
| `exact_memory` | `exact-memory/1` | counts (order, discount, floor) | #240 |
| `mixture` | `mixture/1` | `exact` of kind `log_linear`, no mask terms | #240 |
| `composition` | `composition/1` | stages `[exact_memory]` only, `exact_prefix`, no slot rules | #240 |

The exact read is not an `Address` implementation. That is status.md row 3's existing debt, not an exception made for
format 3. A model that uses it (native-0b) does not count toward condition 3. A composition without the open vocabulary
names no unknown token (`ComposeConfig.unk` is given exactly when `spell` is).

## Export without a base

`sections::write(base, out, sections, ...)` adds sections to an existing checkpoint. That base is the inherited
dependency rule 1 forbids. Format 3 needs a writer that builds the vocabulary, the arrays of the model stages, the
config (with the policy block above), the sections and per-section provenance from fitted parts alone.

- `sections::write_native(parts, policies, provenance, out)`: one writer, with the same typed refusals as `write`. The
  loader's round trip is tested section by section.
- `qlm-cli fit --from-scratch CONFIG POPULATION OUT`: the orchestration. It records the four hashes (checkpoint, engine
  binary, config, population) in the checkpoint's provenance.

The fitting procedures are the engine's (`fit::*`). The order and the population are the research layer's. The CLI
runs a declared plan and invents no step of its own.

## Order

1. Policy block schema, and the typed refusal of a missing key (engine; no fitting).
2. `write_native` with round-trip tests on a small synthetic model (engine).
3. Format-2 loading deleted and refused with a typed error (engine), with gates re-pointed at the frozen engines. This
   must land before DEL4-native-1 is promoted.
4. Plan-driven `fit --from-scratch`. It starts only when the owner opens fitting.
