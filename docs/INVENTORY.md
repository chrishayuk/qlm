# Implementation inventory (2026-12-05)

What the engine implements, what is still Python-only in the research repo (`q-lm`), and the consolidation plan.
Reconciled against qlm `12c9add` and q-lm `1eddea9`. The research repo's file-by-file list is
`q-lm/docs/architecture/prototype-inventory.md`.

Classes: **native** (in the engine, with parity); **port** (qualified, being ported); **generalise** (native, needs a
wider contract); **defer** (experimental); **investigate**.

## Language model (`qlm-block`)

| mechanism | engine | Python reference | in FR | checkpoint | parity | class |
|---|---|---|---|---|---|---|
| embeddings (PPMI-SVD) | `embed` loads a matrix only | `v6/embed.py` (producer) | yes (`ein`) | yes | none | investigate: native statistical learning, after the story port |
| HMM: Baum-Welch, forward filter | `hmm`, `fit/hmm` | `v5/hmm.py` | yes | yes | 1e-12 | native |
| role blocks (occurrence, static, attended) | `role` | `v6/ctx10k.py` | yes (H1, K4) | yes | yes | native; exposed to Python in PR 2 |
| attention addressing, routing, read | `address`, `route`, `read`, `attention` | `v6/fblock.py`, `v6/t2r1.py` | yes | yes | yes | native |
| attention learning (local credit, value tables, cooperative step) | `fit/attention` | `v6/lcurve.py`, `v6/coop_attn.py` | yes | yes | yes | native; per-pair weights exposed in PR 2 |
| penalised, grouped, soft-tied readout | `readout/linear` | `v6/pread.py` | yes | yes | yes | native; logits for a given X, W exposed in PR 2 |
| F3 key-value memory | `memory` (v1, v2) | `v6/fblock.py` | no (`use_ffn: false`) | yes | yes | native; not the M0/M1 tables |
| value tables by graph walk | `fit/values` | none (engine first) | no | yes | contract tests | native |
| story counts, saturating log(1+n) | none | `v6/refit_h1k4.py` (+5 copies) | story arm | no | none | port (PRs 3-5) |
| PMI triggers | none | `v6/trigger_night.py` | story arm | no | none | port |
| signed class-preserving correction | none | `v6/refit_h1k4.py` | story arm | no | none | port |
| in-sentence repetition | none | `v6/refit_h1k4.py` | story arm | no | none | port |
| copy pointer, entity slots, mechanism selection | none | `v6/bind_night.py`, `entity_slots.py`, `bind_mix.py` | no | no | none | defer |
| TRANSFORM-001 M0, M1, M2; M3 | none | `v6/transform_*.py` | no | no | none | defer (M0 is 976 MB dense at 10k) |

The story memory is ported as two operators and a story state, not one module per mechanism:

- **additive logit evidence:** z'_w = z_w + Σ_i β_i φ_i(s, w), before the softmax;
- **class-preserving redistribution:** q_w = P(C_w) · p_w e^{b g_w} / Σ_{u ∈ C_w} p_u e^{b g_u}, after it.

Their contracts do not depend on where the evidence comes from, and the order of application is explicit.

## Computation (`qlm-alu` → `qlm-store` → `qlm-step` → `qlm-program` → `qlm-synth`)

| mechanism | module | class |
|---|---|---|
| graph search, provable deduplication, refinement | `qlm-synth::{search, space, refine}` | native |
| program graphs, composition, execution | `qlm-program::{graph, compose, exec, rules}` | native |
| capability identity and library | `qlm-program::capability` | native |
| call cache, operation memory | `qlm-synth::cache`, `graph::Memory` + `Store::viewing` | native |
| term synthesis, observational deduplication, capability selection, staged budget (`Meter`), number words | branch `qual/stack` (PRs #23-25) | mid-training: qualify and merge first |

The computational Store is not the language model's memory: the Store is an exact single-key lookup that errors on a
miss, while language-model memory is a similarity-weighted, normalised read. Capability selection is a hard top-k over
integer counts. No shared abstraction is warranted.

Budgets: the computation track's are already layered (`Limits` → `Budget` → `Work` → `Meter`). `qlm-wgraph`'s
`Budgets` bounds results, not work. Shared budget semantics are reviewed after `qual/stack` is qualified.

## Known naming collisions (open)

`qlm_synth::address` (branch: capability selection) against `qlm_store::Address` and `qlm_block::address`;
`Selection`, `Rule`, `Library`, `Budget`/`Budgets`; three functions named `acquire`; the checkpoint flag `use_ffn` names
the F3 memory (`use_memory` is accepted beside it from PR 1 (#27); conflicting declarations are refused).

## Consolidation sequence

Each PR is separate and reviewable; 1 to 4 are stacked (each on the one before).

| PR | scope | pull request |
|---|---|---|
| 0 | hygiene: merged branches and worktrees removed, `make check` with `--all-targets`, this inventory | #26 |
| 1 | checkpoint validation and provenance (`config.requires`, `use_memory`, engine revision) | #27 |
| 2 | Python bindings: role blocks, sessions, attention weights, readout logits | #28 (on #27) |
| 3 | story state and the two probability operators (`correct`, `story`) | #29 (on #28) |
| 4 | native multi-sentence scoring and generation (`StorySession`, `qlm story`) | #30 (on #29) |
| 5 | derived FR-story checkpoint (exploratory) and research-path migration | q-lm (`v6/derive_story_fr.py`, `v6/story_fr_parity.py`) |
| 6 | coordinate the pending mid-training merges | `qual/stack` (#23, #24, #25): qualification report, no refactors |
| 7 | native statistical representation construction (counts, PPMI, SVD, k-means) | later; not required now |

`qual/stack` and this sequence merge without conflicts in either order (checked with `git merge-tree`).
