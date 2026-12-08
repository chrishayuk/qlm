# Code: crates, layering, and how Python wraps the engine

## Crates (no crate depends on one above it)

```
qlm-alu      shared identity (NodeId, Value::Ref), exact typed values, elementary operations
  ├── qlm-store    memory: registers, addressable memory, read-only windows, atomic writes
  │     └── qlm-step     bounded execution: atomic budgeted instructions, traces, replay
  │           └── qlm-program  executable capabilities: program graphs, exec (traced calls), content-addressed
  │                 │          library and its JSON form, modes, effects, derivation templates
  │                 └── qlm-synth    capability acquisition: search, refinement, terms, staged search, selection,
  │                                  effect acquisition, promotion of cycle templates
  └── qlm-wgraph   the working graph: typed state, regions, statistical and dense features, the Address contract,
                   lift tables, the decoder
qlm-block    language: representation, addressing kernels, token graph, reads, transforms, readout, learning (fit/),
             the bounded cycle, effects on the graph, capability addressing, orchestration;
             depends on qlm-wgraph, qlm-program and qlm-format
qlm-format   checkpoints · qlm-metrics observability · qlm-python (import qlm) · qlm-cli (the qlm command)
```

Responsibilities:
- `qlm-alu`: identity and typed values.
- `qlm-wgraph`: state, addressing, reading and writing.
- `qlm-program`: executable capabilities and composition.
- `qlm-step`: bounded execution.
- `qlm-store`: memory.
- `qlm-synth`: acquisition.
- `qlm-block`: language, orchestration, learning and readout.

Do not add a crate to solve fragmentation; connect the existing ones.

**Serialisation placement.** A form lives in the lowest crate whose objects it describes:
- the capability library's store form and the program, operation and node forms it uses:
  `qlm_program::capability::json` (one implementation; `qlm-synth` re-exports it as `qlm_synth::json::*`, and
  `qlm-block` reads the checkpoint section `capabilities/1` with it);
- `qlm-synth`: only the acquisition request and result forms, and curriculum export import, built on it;
- `qlm-block::sections`: the checkpoint sections; `qlm-format`: the checkpoint container and its hashing.

## Where code goes

1. Machinery in Rust, knowledge as data ([principles.md](principles.md) §4).
2. A new mechanism goes in the crate of its element: state and addressing in `qlm-wgraph`; execution in
   `qlm-program`; acquisition in `qlm-synth`; language-side kernels, transforms, readout and learning in `qlm-block`.
3. Small files (aim under ~500 lines). Names say what they are.

## Python wraps the engine

`import qlm` is the only way experiments reach the engine:
- **The package is thin.** It re-exports engine types by architectural element and adds conveniences (loading,
  sessions, text encoding).
- **It implements no mechanism the engine has.** Where Python still holds a mechanism (named read policies), it is
  listed as transitional and scheduled for Rust. The `sentences/1` text layer is the engine's (`TextLayer`, beside
  `SpellVocab` in qlm-block `spell`); its former Python copy is a test reference (`python/tests/text_reference.py`).
- **Stable and transitional names are separate.** The stable API is the top-level `qlm`. Per-mechanism sessions that
  the convergence replaces live in `qlm.transitional`, and new experiments must not build on them.
- **The research layer** (`chrishayuk/q-lm`) prototypes new mechanisms. It may prototype in Python, but:
  - a prototype must follow [principles.md](principles.md) §5;
  - once a mechanism is in the engine, experiments call the engine and not a Python copy.
- **Debt: `python/research/` in this repository.** Research-layer adapters (`arch_candidate`, `arch_gates`,
  `arch_backend`, `numop_policy`) still live in the engine repository and read a q-lm-arch checkout. They take it
  from `QLM_ARCH`, which is required (no default path to another agent's worktree). Moving them out of the engine
  repository is open.

The package layout is documented in the package itself (`crates/qlm-python/python/qlm/__init__.py`).
