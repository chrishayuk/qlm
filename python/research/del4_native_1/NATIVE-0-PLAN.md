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

**Amendment 1 (19 Dec), from the independent overlap check:**
- The original population (27445c90) was NOT CLEAR. Its readout shared 479 masked 13-word runs with
  TinyStories validation that the reference text does not share.
- `amend_a1.py` drops every readout story that contains one of those runs. Whole stories are dropped, so
  every kept story is intact and in its original order.
  - The run list is `residual13-readout-tsval.txt`, sha256 632d96ab…f636d.
  - Tokenisation is the audit's own `toks()`, taken from overlap.py (907fa1fd) after its hash is verified.
- All 479 runs were found. 308 stories and 4,845 sentences were dropped. 9,692 readout stories remain.
- Readout-a1 text: `3b1918968e63f92cdd8b7e0b8625d73867900bec9cc324ac34d384035f801c45`.
- Manifest `population-native-0-a1.json`: **`a753a386eb4407a40fd7b1fb9f15e87443ffe78660e04d74a40f6ab5e585587f`**.
  This is the fit population once the rerun check is CLEAR.
- The original files and manifest are kept. Statistics are unchanged.
- 101 short strings (1-3 tokens) from ARC and CLUTRR are recorded, not excluded.

## Sections, in the order I need them from `write_native`

| # | Section | Fit | Why |
|---|---|---|---|
| 1 | vocabulary + `embed` | PPMI + SVD over the statistics range | the model core |
| 2 | `attention` (explicit), `bands`; relevance `m`, `bb` by least squares; `qb` declared zero | statistical fit of the existing address form, **no credit rounds** | addressing |
| 2b | `roles`: H1 occurrence HMM (Baum-Welch, `qlm.Hmm`) and K4 attended table | P from the SVD of log A·E, mu and scl from the readout split, table = mean forward posterior | context classes (the FR gain) |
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

Section 1's embedding is declared as follows (`fit::embed`, engine/fit-embed):
- context offsets -2, -1, +1 and +2, kept separate, with START and END padding;
- PPMI with context smoothing alpha 0.75, keeping entries with pmi > 0;
- deterministic randomized SVD with dims 64, oversample 10, **power_iters 20** and a declared seed;
- E = U·sqrt(S).

These are the same statistics as v6/embed.py, computed by the engine on `statistics.txt`. The engine
reports PPMI as bit-identical to the reference and SVD error below 1e-3 at 20 iterations. The values
are recorded in the section's provenance.

**Fit recipe and the credit boundary (19 Dec).** B2Y's base was built through these stages:
1. embedding;
2. HMM;
3. F1 least-squares representation;
4. BC attention;
5. penalised readout;
6. H1+K4 roles;
7. coopFR;
8. assembly;
9. story memory;
10. dV, V2 and Ux heads.

The ordered recipe is `qlm-archive/experiments/mr-009-2026-12-12/DV3C-RECIPE.md`. Four of those stages fit
by local attention credit through a frozen readout (transitional, principles.md §3):
- BC attention: attnscale/lcurve rounds;
- day100k's B/BC arms;
- coopFR's attention step;
- gen003's dV, V2 and Ux.

native-0 uses **none** of them. The constitution forbids any new use of that credit, and native-0 is meant to
show what the permitted mechanisms learn. So:
- addressing is the least-squares relevance (fblock `fit_att`) with fixed band biases;
- `values`, `context` and `head2` are omitted and recorded as missing capabilities;
- the gap this opens against B2Y is measured, not hidden. The N0-uniform arm gives the floor.

B2Y has `kmem: 0`, so there is no k-means memory to fit.
Engine mechanisms the fit needs that main does not have:
- PPMI+SVD embedding: #237;
- least-squares relevance;
- HMM class initialisation;
- role-block construction (P, mu, scl, attended table).
These are requested from the engine owner. They are not to be reimplemented in research code.
**Order (coordinator, 19 Dec; the owner may overturn it):**
1. **N0a-minimal**, the first checkpoint: embedding (#237), least-squares relevance (`fit::relevance`,
   engine item (h)) and the penalised readout.
2. **N0-roles**, the second checkpoint: H1/K4 roles, after (i) HMM class initialisation and (j) role-block
   construction land.

The fit::relevance parity reference is q-lm `v6/fblock.py` at 6873f16, sha256 30488463…a732.

**Missing capabilities against B2Y, one row per omitted stage**, so that the gap can be attributed stage by
stage:

| B2Y stage | B2Y arrays | Reason omitted |
|---|---|---|
| BC learned attention (attnscale/lcurve rounds) | `m`, `qb` refit | transitional frozen-readout credit, principles §3 |
| day100k B/BC arms | attention refit | transitional credit, principles §3 |
| coopFR attention step | `m`, `bb`, `qb` | transitional credit, principles §3 |
| gen003 dV, V2, Ux heads | `values`, `context_*`, `head2_*` | transitional credit, principles §3 |
| story memory and opening prior (story001, derive_story_*) | `story_*` | `story_read` is credit-fitted; story coefficients fitted on dev |
| interaction block | `interaction_*` | DB-19: all zero in B2Y, no section |
| readout refit | `readout_refit` | DB-21 |
| copy and evidence steps | `steps_*` | fitted with autodiff |
| H1/K4 roles | `h1_*`, `k4_*` | not omitted: deferred to N0-roles |

Stages 1-4 (including 2b) are native-0a: language only.

**Waiting on read wiring (19 Dec).** Format 3 refuses every read section (`NativeRefusal::UnwiredRead`)
until an engine PR wires that read to its policy groups. That PR must also test that the declared budget
controls the read. This was the guardian's finding on #238: a read under a null policy would claim a policy
nothing reads. Stages 5-7 wait on those PRs:

| Stage | Sections | Waiting on |
|---|---|---|
| 5 | `exact_memory`, `mixture` | read-wiring PR for the counted memory |
| 6 | `spell` | read-wiring PR for spelling |
| 7 | `slots`, `numeric_read`, `read_policy`, `read_templates`, `composition` | read-wiring PR for the numeric read and the composition, plus S3 holder edges and L1 |

Agreed order (coordinator, 19 Dec):
1. **One wiring bundle:** `numeric_read`, `spell`, `capabilities` (with `execution_contracts` if the
   library has contracts), `read_policy`, `read_templates`, `slots` and `composition`.
   - `spell` is required, because the numeric read sits above the open vocabulary (`Sections::check`).
   - `capabilities` is required, because the numeric read resolves its operations' ids there.
   - Policy groups: the numeric read uses search, commit, reweight and retention; slots use versions and
     identity.
   - Exit test: a required group cannot be null while its read is present, and the declared budget
     controls the read.
2. The counted memory (`exact_memory`, `mixture`) last.

**Open: where native-0b's capability library comes from.** Earlier this plan listed `capabilities: none`.
That holds for N0a only. Copying B2Y's `capabilities` section would inherit a B2Y section, which is
forbidden. The library has to be acquired fresh, independently of B2Y: either by the engine's acquisition
path (qlm-synth), or from a declared primitive set whose provenance is recorded. This needs a ruling before
0b.

**Provisional coordinator ruling (19 Dec), flagged to the owner, who may overturn it:**
- **(a) is the target.** The library is acquired fresh through qlm-synth.
  - It comes from a non-benchmark acquisition population that passes its own overlap check.
  - Each program's content id and provenance are recorded.
  - Any operation the numeric read names that acquisition cannot produce is recorded as a missing
    acquisition capability. It is never quietly supplied.
  - Mid-training owns acquisition. The engine owns qlm-synth and anything it lacks.
- **(b) is allowed for N0b only, if (a) is not ready when the wiring lands.**
  - Each program comes from its program-graph definition, with its content id, and its provenance is
    labelled "supplied".
  - Each supplied program is listed in the missing-acquisition register.
  - All five arms use the same library, so it does not confound the edge comparison.
  - An N0b on a supplied library is a measurement, never a promotion candidate. Native-1 needs an
    acquired library.
- **(c) is refused.** Re-declaring B2Y's library is inheritance.

**Owner ruling (19 Dec), which confirms the above with one refinement: two native-0b models.**

| Model | Library | Purpose |
|---|---|---|
| Native-0a | none | language acquisition |
| **Native-0b-S** | supplied primitives, each with its content id and provenance labelled "supplied"; the same primitives in every comparison arm | an explicitly labelled experimental control that isolates graph reasoning |
| **Native-0b-A** | acquired fresh through qlm-synth (mid-training) | the same experiment repeated, to show autonomous acquisition |
| Native-1 | acquired only | promotion candidate |

- 0b-S and 0b-A use the same execution, addressing, selection and settlement machinery.
- Neither may inherit a B2Y section, mix acquired programs with silently supplied ones, contain benchmark
  logic or use a second execution path.
- Each runs the five-arm comparison: N0a / N0b / E-remove / E-reverse / E-control.
- Language quality, graph dependence and capability acquisition are reported separately.
- Graph-reasoning measurement is not delayed for acquisition. 0b-S goes first, once the numeric wiring
  bundle lands. 0b-A follows when the acquired library exists.

**Format-3 admission today (#238 at 3bb28fc1):**
- The model config is an allow-list: arm, d, dq, top, bands, soft, use_att, use_memory, memory_semantics
  and attention. Settings go in the model provenance.
- `requires` is empty.
- Every policy group is null.
- No section is admitted, model sections included.

So N0a-minimal (sections 1-3) is writable now. Readout rows (section 4) and the N0-rows arm wait on that
section's admission. Roles (2b) and N0-roles wait on the roles feature's admission. Stages 5-7 are native-0b.

Excluded, each documented as a missing capability or a deliberate omission:
- `interaction`: DB-19, no section.
- `readout_refit`: DB-21, credit through the frozen readout.
- `story_read`: fitted by local attention credit, which is transitional.
  No new lineage adds it. Its missing story-context gain is recorded.
- `steps` (copy and evidence steps): the B-lineage fitted them with autodiff.
  They are absent until a permitted fit exists.
- `capabilities`: none in N0a. N0b needs a freshly acquired library (open question below).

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

## Integrity checks before any measurement (owner 19 Dec)

Each check must pass on the fitted checkpoint before any measurement is read.
- **No inherited parameters.**
  - No native-0 array may equal a B2Y array. The check compares the sha256 of every array with the sha256
    of all 127 B2Y-mv16 arrays.
  - No provenance dependency may name a B2Y file. The embedding is rebuilt by the engine from
    `statistics.txt`, never loaded from `embed-100000-svd-64.npz`.
- **No compatibility path.** Three loads must each fail with the typed error the format names:
  - B2Y-mv16 loaded by the native-0 engine;
  - native-0 loaded by B2Y's frozen engine;
  - a copy of native-0 with one policy key deleted.
- **No silent fallback.** Each ablation checkpoint below has a declared reason for every absent part:
  - Loading it must not reach any default.
  - The loader's record of which part reads each array must list only the sections present.
  - A read that needs an absent section returns a typed refusal or a declared null, never a value.

## Ablations (data, never engine flags)

Each arm is its own checkpoint, written by `write_native` from the same fitted parts with one change.
It has its own hashes. Arms are fitted once and only subtracted.

| Arm | Change | Question |
|---|---|---|
| N0 | full native-0a: sections 1-4 | reference |
| N0-rows | no `readout_rows` | how much prediction comes from features read off the graph rows |
| N0-roles | no `roles` (H1/K4) | what the HMM context classes add |
| N0-uniform | `attention` declared as uniform over the window (a declared policy, not a fit) | addressing compared with no addressing |
| N0b | full native-0b: sections 1-7 | reference for capability |
| N0b-exact | no `exact_memory` / `mixture` | contribution of the counted memory |
| N0b-holder | `read_templates` without the holder-relation features | does ownership depend on the holder relation (CAP-OWN-001 G-simplest) |

The graph-edit ablations below are the other kind: the checkpoint stays fixed and the working graph is edited.

## Mandatory comparison (owner 19 Dec)

All five arms use the same population (manifest a753a386, Amendment 1) and are scored on the same harness:

| Arm | What it is |
|---|---|
| N0a | fresh statistical acquisition: sections 1-4 |
| N0b | N0a plus the graph mechanisms: sections 5-7, with holder features |
| N0b + E-remove | N0b with the relevant edges removed, text fixed |
| N0b + E-reverse | N0b with the relevant edges reversed or re-pointed, text fixed |
| N0b + E-control | N0b with irrelevant edges changed. Declared outcome: no change, bit for bit, with zero stale dependents |

The ownership starting point stays recorded as B2Y 0/48 individual, with the product returned on 28/48.
The other ablation arms above are additional, not substitutes.

## Early measurements

All three run on N0 and the arms above. B2Y-mv16 runs on the same harness as the comparator. Each result
records the checkpoint, engine .so and CLI, config and population hashes, and is checked at runtime for the
identity it actually loaded. A measurement a checkpoint cannot perform is reported as N/A with its reason,
never as 0.

### (1) Language acquisition

- **Prediction:** known-word bits per position and perplexity on delivery's TinyStories development set
  (`D/records/DEL3-B1M-stories.npz`: 430 stories, 85,640 positions).
  - Use delivery's protocol: a session per story, scoring before each target is pushed, unknowns excluded
    from loss only, and identical finite rows in every comparison.
  - Publish coverage and every exclusion.
  - B2Y reads 3.5229 bits on this set. The CONFIRM-3 population is never reused.
- **Generation:** GEN-E protocol, the first 120 openings, scored by two blind readers with rubric v2.
  Also report the stop rate and loop rate with the declared generation settings.
- **Cost:** load time, net words/s in delivery's unit (excluding load), and peak RSS, measured in a quiet
  window. Also each fit stage's wall time and peak RSS.

### (2) Graph dependence (text fixed, parameters fixed)

Each edit is one `GraphEditRequest` on the working graph. It is recorded in `graph_edits()`, and replay must
be equal. For each edit, report:
- the change in the next-token distribution (KL in bits, on finite rows) and in the top-1 token;
- the declared expected outcome, and whether it occurred.

| Edit | On | Expected |
|---|---|---|
| E-slot | StoryState slot value, using the r3 intervention harness reused unchanged | prediction follows the edit; B==F reconstruction |
| E-remove | delete a relevant relation: holder edge, or the identity link of a repeated name | the dependent read loses that support, or refuses with a typed error; no value is invented |
| E-reverse | re-point or reverse a directed relation: holder to the other name, or transfer direction | the answer follows the edited relation |
| E-control | an edit to a relation no read uses | prediction bit-identical, with zero stale dependents |

For N0 (language only), E-slot and E-control apply. E-remove and E-reverse are N/A until 0b, which has
holder edges, because N0 does not read typed relations. That missing capability is the reason. N0's
dependence on graph rows is measured by the N0-rows arm and by `set_readout_rows` interventions.

### (3) Semantic acquisition on unseen examples

All of these sets are evaluation only. They are made by their owners and frozen before the native-0
checkpoint exists. Nothing is fitted on them or on their templates.
- **Ownership:** CAP-OWN-001, run under its preregistration.
  - Dev: 48 cases, G-construct to G-controls.
  - Confirm: 192 cases, sealed, read once after the freeze.
  - B2Y reference: 0/48 individual, with the product returned on 28/48.
- **Identity, corrections, deferred resolution:** frozen 19 Dec by the semantic graph session, evaluation only.
  - Location: `qlm-archive/experiments/sem-acq-2026-12-19/`.
  - PREREG.md: `18f5807d4e29bf8fe7e6f2294177a84f4fa5cdd279c29cddb7b9be0c2e8cf466`.
  - Generator population.py: `6fba991a7520abef658f71b8cfaeaeeeb2ea982ce01a96a65a481dccb7f4db26`.
  - Simplest-rule control simplest-rule.json: `5becdb8b97020f35e554af5d64ae359642be42887b09cee9ebf5952c69456b4e`.
  - The sets run under that PREREG with the same arms as CAP-OWN-001: S3/D-only, L1 and L1-ablated.
  - Every row has a graph-edit arm with the text fixed. On the namesake, coreference, current and
    unaffected families, the simplest rule also passes, so G-edit is the gate there.
  - `version_retract` and `evidence_repoint` are N/A until S3 is in production.
  - Confirm sets are sealed and read once after the freeze. Hashes were verified by pre-training without
    reading the rows.

| Set | dev (rows) | confirm (rows, sealed) |
|---|---|---|
| CAP-ID-001 (equal words with different referents; name and pronoun) | `24cee5d4762973d7322e364c9adc1ec4eebb965923f093954ff2f0f6f2b69ccb` (48, 40 scored) | `3f250141e4bb4bbd8979cc23faa85c1f3bb53796989fb93c3d253c73c9852efa` (96) |
| CAP-CORR-001 (latest version read, superseded version retained, stale results ineligible) | `6f47eb04886c2d52ac831fed78f1b3947351c892c51cc4b6bead8dad35b3e03a` (48) | `2d196a71bc7f39cda748ddee9cc3195b10dfc111971e158e6aed52dddfcd3cb8` (96) |
| CAP-DEFER-001 (Pending with a resumer, resumed on binding, never invented) | `c9ca384c81da4d422eb5001f57068e0e33a4b42986d0585be981d75dbcab81e7` (48) | `701a378cff759357cabc637f6286228ff529e4222199a169e6713b26827cda3c` (96) |

On N0 every semantic measure is N/A, because N0 has no numeric or slot sections. They are first scored on
N0b.

## Model workbench

native-0 has to be runnable in the delivery workbench (`qlm-workbench/workbench/bridge.py`).
- The checkpoint is copied once to an immutable path, `qlm-model-history/DEL4-native-0/weights/`, and never
  rebuilt there.
- The package is built from the fitting engine revision into its own `pkg-<rev>` directory.
- Workbench needs a `CONFIG` entry giving the checkpoint, the package and the revision, and a `MANIFEST`
  entry with the manifest sha256. That change is delivery's, in its worktree. I supply the hashes.
- Chat, Compare against B2Y and Playground should work as soon as the package opens a format-3
  checkpoint.
- The B2Y benchmark adapters (LT-94, CAP · Development) are B2Y-specific. On native-0 they report N/A
  until delivery points them at the format-3 session.
- Peak RSS has to stay under the workbench's 1024 MiB admission limit, or the limit is raised explicitly.
