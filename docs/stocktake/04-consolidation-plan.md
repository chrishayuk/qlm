# Consolidation and migration plan (for review, 2026-12-08)

For each concept, the table gives the canonical abstraction, how we migrate to it, the compatibility impact and the
acceptance test. Every step is on a branch, ships with parity tests, and is reviewed before merge. Nothing is deleted
until its replacement has passed parity.

| # | concept | today | canonical | migration | compatibility | acceptance |
|---|---|---|---|---|---|---|
| C1 | node identity | `wgraph::NodeId = usize`; `alu::NodeId(usize)` unwired; `Address::Node` only in tests | `qlm_alu::NodeId` used by wgraph; `Ref::{Node, Model(CapId \| Row)}` | wgraph depends on alu; the type alias becomes the newtype; conversions disappear | wgraph's public `NodeId` changes type; Python sees ints, unchanged | wgraph WG-001 parity (Python `test_parity.py`) unchanged; a round trip of `Value::Ref` through `Address::Node` |
| C2 | typed state | features are `i64 → f64` only | features + exact attributes (`alu::Value`) + edges + `add_node(kind)` + set mode | additive API; existing passes untouched | none | new contract tests; WG-001 parity unchanged |
| C3 | addressing | 12 mechanisms + `select` | `Address` trait + shared normalisation; implementations Lift, Bilinear, Exact, Counted, Capability | wrap each existing scorer behind the trait (no reimplementation); retire the duplicates once callers move | none until the duplicates are retired | each implementation gives bit-identical scores to the code it wraps |
| C4 | weighted selection | 7 gate mechanisms; mask term ×2 | one contract (weights fixed / counted / EM) | the `CountedGate` and `ReadTables.lam` pair → one; `MaskTerm`/`MaskEvidence` → one | none | outputs identical on fixtures |
| C5 | contextual state | 9 private stores; ≥ 6 token histories | working-graph nodes and edges | vertical slice first: quantities → Result nodes (C7); then slots, collections; span copy and spell memory last | session internals only | cr1-em-native outputs equal (or a documented ε) on the bench smoke and dev sets |
| C6 | execution | 6 executors | `qlm_program::exec` exact; the synth fast path and call cache as qualified optimisations | `call_operation` → `(library, CapId)` through `Library::get` with a memory view; Python executors become test references | the Python bridge signature changes (local branch only) | parity: 1,640 outcomes; capability calls through the graph = `exec::call` |
| C7 | intermediate results | ALU results in a one-entry cache | Result nodes (exact value, derived_from, by, mode) | `Derivation.op: Option<AluOp>` → `{Alu, Capability(CapId)}`; derivations write Result nodes | numeric read outputs unchanged | nr7-em-native outputs equal; results addressable in a test |
| C8 | capability formats | 4 Rust/JSON + pickles, documents, Lean | the content-addressed `capability.rs` store as the model-graph capability section | export curriculum libraries into the store; `library.rs` (splice) archived | synth JSON kept as an interchange format | ids stable across export and import; 12,000-execution identity check repeated |
| C9 | composition | fixed stage list; Python wrappers | phase 1: a schedule over the cycle (same order); later a policy | compose stages become cycle steps; no new Python wrapper layers | #64/#66 stay valid (transitional) | the native reference R3 is unchanged |
| C10 | persistence | ~9 formats; 2 identity rules | FBLOCK + sections for the model graph (capabilities as a section); one identity rule doc | move the lift-table JSON into sections; decide whether `engine_revision` is hashed (proposal: an unhashed field) | ids of existing checkpoints unchanged unless the hash rule changes (then a v3 manifest) | the published qlm-bc/fr load and verify |
| C11 | provenance | ~10 trace schemas | one envelope (checkpoint id, engine revision, step, payload) + node provenance | PassTrace, Provenance, ValueTrace and the synth reports wrap into the envelope | trace JSON readers updated | existing trace tests pass through the envelope |
| C12 | text layer | ts_prep words and `sentences/1` (Python only) | `sentences/1` in Rust | port; `Model.words` delegates | none | byte-identical encodings on the bench smoke texts |
| C13 | Python API | 7 session types; flat exports | `qlm` (stable: load, pull, Model, session) and `qlm.research` | move; keep aliases for one release | deprecation warnings | the wheel smoke test plus every Python test in CI |
| C14 | train/inference parity | fit/attention has its own forward pass | the fit uses the inference Address | parity test first, then share the code | none | gradients against finite differences on execution |
| C15 | defects | CLI silently ignores composition sections | refuse unknown features in `Model::from_checkpoint` | a fix PR (small, independent) | composed checkpoints refused by the CLI until it supports them | a test that a composed checkpoint fails under `block predict` |

**Retire after migration (archive with a tag, never delete history):**
- `qlm-synth::library` (splice);
- `qlm-grammar` (move it to the research repo);
- duplicate Python story-memory copies;
- span copy and spell memory as separate stores;
- duplicate sha256 helpers (keep `qlm-format`'s).

**Keep as efficient implementations** (they carry the same semantics):
- KN5 and exact tables, packed count tables;
- the char n-gram;
- the synth i64 fast path and call cache;
- the block's dense bilinear kernels.
