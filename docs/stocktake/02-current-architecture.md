# Current-state architecture (2026-12-08)

This describes what the code does today, not what DESIGN.md says. Paths are in `chrishayuk/qlm` at origin/main unless
marked otherwise. Detailed evidence is in `q-lm-arch docs/architecture/graph-native-review-2026-12-07.md`.

## 1. Three engines that do not meet

```
   language model (used)          original graph (unused)        computation
   ─────────────────────          ───────────────────────        ───────────
   qlm-block                       qlm-wgraph                     qlm-alu → qlm-store → qlm-step
     FBLOCK: embed, read,            Graph: token nodes,            → qlm-program (program graphs,
     heads, transform, state,        typed sparse features,           content-addressed library)
     story, interaction              lift addressing,               → qlm-synth (acquisition, select)
     + 13 ported mechanisms          indexed writes
     (Python wrappers in             Decoder (signed log-linear)
      q-lm-arch v6: 7 layers)
            │                               │                                │
            └──────── no shared type ───────┴──── NodeId/Value::Ref unwired ─┘
                         only link: qlm.call_operation (local branch, Python glue)
```

- `qlm-block`'s dependencies are format, alu, num-traits, rayon, matrixmultiply and serde_json. It has no dependency on wgraph or on the program crates.
- `qlm-wgraph` is used only by qlm-cli (the WG-001 demo) and qlm-python.
- `qlm_alu::NodeId`, `Value::Ref` and `qlm_store::Address::Node` are documented as the same identity as `qlm_wgraph::NodeId`, but no conversion exists; they are used only in tests.

## 2. How the reference model runs (cr1-em)

The pipeline is fixed: the engine block runs, then seven Python layers mix their probability distributions over its output. The layers, each with private state:
1. KN5 n-gram memory
2. entity mask
3. slot state
4. open-vocabulary spelling
5. operation read
6. Boolean read
7. collection read

Natively, compose (#64/#66) chains `lp = s.apply(lp)` over a fixed stage list, with one stage per kind and spelling outermost.

**No computation result is written anywhere a later step can address.**

## 3. State inventory

| kind | count | examples |
|---|---|---|
| per-document private stores | 9 | slot store, slot session, span copy, spell memory, mask evidence, exact history, value-read session, numeric cache, composed word stream |
| private copies of the token stream | ≥ 6 | |
| static learned tables keyed by context | 5 + block tables | exact memory, read tables, counted gate, char n-gram, answer table; block embed, keys, values, HMM, readout |
| addressing mechanisms | 12 + 1 | lift, bilinear (inference and fit copies), story read, memory nearest-key, story triggers, slot lookup, span overlap, spell dot product, comparison cosine, derivation enumeration, question-frame finding; synth `address::select` (needs expected outputs) |
| gate / λ mechanisms | 7 | mix::Gate, fixed log-linear weights, ReadTables λ and μ, span sharpness gate, spell λ, CountedGate (×2), value-read min λ and post μ |
| executors | 6 | exact exec, rule form, synth i64 fast path, modes::Executor, synth call cache, call_operation |
| capability or library formats | 4 | |
| persistence formats | about 9 | FBLOCK v1 and v2 with sections, synth JSON, capability store (own hash rule), wgraph lift JSON, research npz/pkl, pull registry, trace JSON, metrics run directories, bench JSON |
| identity rules | 2 | checkpoint id (manifest sha256, includes engine revision); capability id (structural sha256) |
| trace schemas | about 10 | PassTrace, Provenance, Counterfactual, Explanation, ValueTrace, StepRecord, modes::Report, stages::Report, RunDir events, trace JSON |
| session types (Python) | 7 (+1 on #66) | |
| sha256 implementations | 3 | |

## 4. What is graph-native today

| component | verdict |
|---|---|
| wgraph Graph, lift, node | graph-native. Gaps: token nodes only; written features are addressable but cannot be read as values; passes are fixed |
| qlm-program program graphs and library DAG | graph-native internally; no language identity |
| block heads | partly: the first pass writes values that later steps read; keys are never written |
| block address, read, attention | partly: bilinear addressing over static per-token keys |
| slots | graph-shaped but private (an edge store in a BTreeMap) |
| quantity derivations | `Operand::Derived` is a local write → re-address, discarded after each read |
| everything else | drift: tables and gates over private state, mixed into a probability vector |

## 5. Known defects found by the stocktake (not fixed)

- **The CLI drops composition sections without saying so.** `qlm block predict` loads a composed checkpoint and runs only the base. `SUPPORTED` accepts the features without reading them (`qlm-block/src/model/load.rs:26-46`), which contradicts SECTIONS.md's "refused, not ignored".
- **The checkpoint id includes `engine_revision`.** Identical content written by two builds gets two ids. SECTIONS.md:18 overstates the identity rule.
- **`fit/attention` has its own forward pass**, tested only against an in-test naive version, not against `Model`.
- **CI runs no Python parity tests**, and several Python tests are in no make target.
- **There are no tests for** `call_operation`, qlm-python (0 Rust tests), `graph.rs` and `lift.rs` of wgraph, or the CLI on sectioned checkpoints.

## 6. Where the docs are wrong

- **DESIGN.md:**
  - "No layer sequence is hard-coded" is true of wgraph only.
  - "Tokens are the whole cache" is false.
  - It describes heads as "not built".
  - It names `qlm-runtime` as next.
  - "Every other learning rule stays in Python" is false (fit/values, fit/story_read, fit/interact).
  - It does not mention qlm-alu, qlm-store, qlm-step, qlm-program, qlm-synth, qlm-grammar, or ten qlm-block modules.
- **INVENTORY.md:** story, slots and span copy are marked "port/defer", but all three exist.
- **PARITY.md:** covers only wgraph, HMM and FBLOCK.
