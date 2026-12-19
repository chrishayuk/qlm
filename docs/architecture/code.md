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

## Optional Python interface

Apply the [Rust-only model lifecycle](principles.md#rust-only-model-lifecycle). The Rust CLI
and thin Python bindings call the same Rust APIs. No model operation may require a Python
interpreter or package. Build the engine with
`cargo build --locked --workspace --exclude qlm-python --lib --bins`.
Run `sh scripts/architecture/rust-only.sh` for component checks.

Use Python for external orchestration, preparation, reporting, benchmarking and isolated
verification. A reference may consume predictions for comparison. Never use its output to
construct a candidate. Pass prepared documents and declared configuration to Rust. Let the
engine derive identities, token ids, training rows, policies, learned parameters and sections.

The [dependency register](python-debt.md) records remaining callers. Keep the historical
`QLM_ARCH` adapters and `qlm.transitional` out of native acquisition and inference.
The package layout is documented in `crates/qlm-python/python/qlm/__init__.py`.
