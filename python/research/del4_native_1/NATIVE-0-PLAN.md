# DEL4-native-0 plan (draft, pre-training, 19 Dec)

Status: **cleared by the owner on 19 Dec** to fit once the engine's embed port and `write_native` are on main.
Prepare until then. Delivery's overlap check comes first.
native-0 is a small fresh fit ahead of native-1. It inherits no B2Y parameters,
sections, predictions or legacy paths. B2Y (08a5777f) stays the frozen comparator.

## Population

- Statistics (counts, PPMI+SVD, exact memory): `train.txt` source IDs [0, 5000).
  This is a prefix of native-1's estimation range, so native-0's population is a subset of native-1's.
- Readout fit: `new.txt` source IDs [20000, 30000).
- Both files are TinyStories acquisition text: never a benchmark population, train splits included.
  Story boundaries and order are preserved, and ranges are half-open.
- Before any fit, delivery runs its overlap check, including the 13-word filter,
  against every evaluation population.
- `population0.py` writes the two slices and `population-native-0.json` to
  `qlm-archive/experiments/DEL4/DEL4-native-0-population/`. It never overwrites.
  The manifest sha256 is 27445c907a6b220be97a79fca59c84addc6d5b2ca344275bffb8af82e46e31fb.
- statistics: 5,000 stories, 74,688 sentences and 949,970 tokens.
- readout: 10,000 stories, 167,426 sentences and 2,025,494 tokens.

## Sections, in the order I need them from `write_native`

| # | Section | Fit | Why |
|---|---|---|---|
| 1 | vocabulary + `embed` | PPMI + SVD over the statistics range | the model core |
| 2 | `attention` (explicit), `bands`, `heads`, `values/1` | fresh statistical fit of the existing address form | addressing |
| 3 | `readout` | penalised log-linear fit | prediction |
| 4 | `readout_rows` (single schema, `exclude_recent` and `target_filter` present) | log-linear terms read as graph rows | graph-derived prediction features |
| 5 | `exact_memory` + `mixture` | fresh counts | counted memory (permitted) |
| 6 | `spell` | fresh character n-grams | open vocabulary, which numbers need |
| 7 | `slots`, `numeric_read`, `read_policy`, `read_templates`, `composition` | after engine item (c) and L1 | ownership and transfer |

On 1c9bbe76 the numeric read already offers the stated quantities as zero-step candidates (coordinator, 19 Dec).
The model gives them almost no weight: read 3 gets p 2.7e-6, against 0.971 for MUL.
The scorer has no feature that links the question's entity to a quantity's holder.
So stage 7's `read_templates` must include features that read holder relations (S3 holder edges, L1).
Without them ownership stays at 0/48, whatever the population. That is the stage 7 acceptance check.

Stages 1-4 are native-0a: language only. Stages 5-7 are native-0b.

Excluded, each documented as a missing capability or a deliberate omission:
- `interaction`: DB-19, no section.
- `readout_refit`: DB-21, credit through the frozen readout.
- `story_read`: fitted by local attention credit, which is transitional.
  No new lineage adds it. Its missing story-context gain is recorded.
- `steps` (copy and evidence steps): the B-lineage fitted them with autodiff.
  They are absent until a permitted fit exists.
- `capabilities`: none.

Relationship-sensitive addressing: until holder edges reach production (engine item (c), #223 then #235),
native-0 uses the existing address form, fitted fresh. Addressing over typed relations is recorded as
missing, and the capability probe measures that gap.

## Policies

Every policy in del4-native-format.md is declared explicitly, with `null` where the contract allows it:
- format 3;
- memory_semantics;
- attention;
- per-read search budgets;
- max_versions = 16;
- max_referents;
- commit_policy;
- reweight;
- wake;
- retention.

## Harness (three tracks)

1. **DEL4-engine:** the del4-measure-1c9bbe76 scripts, unchanged. They run on B2Y-mv16 after every merge,
   with zero differences expected.
2. **DEL4-capability:** a new registered probe set, because the 1c9bbe76 set is spent.
   - It covers ownership, transfer, correction, ambiguity and multi-step reasoning, with totals as controls.
   - A graph-only intervention edits the owner edge while the text stays fixed.
   - Delivery registers and freezes the set before any native checkpoint exists.
   - It runs on B2Y-mv16 now, then on native-0.
3. **Language:** known-word story prediction (bits) on delivery's held-out population, and generation scored
   with blind-reader rubric v2. native-0 is expected to be worse than B2Y, and each regression is recorded.

Ablations are data: a checkpoint without a section, or with that section's declared null policy.
Every result names four hashes: the checkpoint, the engine .so and CLI, the config, and the population.
Fits run one at a time, with a declared memory bound, on AC power only.
