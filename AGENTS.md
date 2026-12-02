# qlm engine: instructions for agents

The architectural principles of Q-LM are defined in the research repository's `AGENTS.md`
(chrishayuk/q-lm): no conventional neural networks, no end-to-end backpropagation, neural models
only as labelled comparators; "not gradient-free". They apply here in full.

## Architecture

Two tracks over shared formats, observability and interfaces (diagram in `README.md`):
- **Language model:** `qlm-block`, `qlm-graph`, `qlm-train`, `qlm-decode`.
- **Computation:** `qlm-alu` → `qlm-store` → `qlm-step` → `qlm-program` → `qlm-synth`, strictly
  layered. Each crate's docs say what it deliberately does not do.
  - `qlm-program` is what an acquired program IS: program graphs (the single representation),
    their rule form and executor; binding, composition and the library of acquired programs
    belong here.
  - `qlm-synth` is how programs are ACQUIRED: search, refinement, and later rule induction and
    mining of recurring structure. A separate `qlm-schema` is deferred until a second kind of
    knowledge (semantic, grammatical) shares those mechanisms.
- **Shared:** `qlm-format`, `qlm-metrics`, `qlm-core`. **Interfaces:** `qlm-python`, `qlm-cli`.

## Where code goes

1. **Machinery in Rust, knowledge as data.** Never compile an acquired algorithm, a task or a
   learned summary into a Rust function. Record the provenance of any summary (supplied,
   inferred, formally verified).
2. **Nothing task-specific in a crate.** Tasks, examples and expected answers belong in tests,
   fixtures or the Python research layer.
3. **A crate is an architectural responsibility, not a technique.** Add modules first. A new crate
   needs a real dependency boundary and agreement; avoid crate proliferation.
4. **One implementation per mechanism.** A deliberate fast path needs a parity test against the
   exact path.
5. **Small files** (aim under ~500 lines), split by concern. **Names say what**, and no name means
   two things across the workspace (open naming issues: q-lm `docs/architecture/review-2026-12-02.md`).
6. **Python is the reference and the harness.** Port only established mechanisms, qualify them
   against the Python reference (parity tests), then call the engine from experiments.

## Engineering rules

- **Tests:** every public mechanism has unit tests for its contract, its error cases and its
  limits, plus parity or property tests where a reference exists. `cargo test`, `cargo clippy
  --all-targets -- -D warnings` and `cargo fmt --check` pass before a commit.
- **Determinism and bounds:** searches and executions take caller-supplied budgets (no defaults
  that hide limits), are deterministic, and support cancellation where they can run long.
- **Coordination:** several agents work in this workspace. Use separate worktrees and branches,
  keep stacked branches stacked, do not change another track's crates or shared interfaces
  without agreement, and bound every job (`perl -e 'alarm N; exec @ARGV' ...`).
- **Git:** commits and PRs carry no attribution trailers. Respect merge permissions.
