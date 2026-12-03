# qlm engine: instructions for agents

This repository is the QLM engine (published): the implementation of QLM. `chrishayuk/q-lm` is
experimentation only; its Python prototypes are parity references for mechanisms ported here.
This file is the canonical statement of the architectural principles.

## Architectural principles

Q-LM is a statistical, graph-native language model. Its objective is to recover transformer
capabilities through alternative computational and learning mechanisms, not to recreate a
conventional neural network in other libraries. Framework independence alone does not establish
compliance: a learned affine map followed by an activation is a neural layer in any language.

### Permitted mechanisms

- Corpus statistics and statistical estimation (e.g. PPMI).
- Matrix and tensor factorisation (e.g. SVD, NMF).
- Probabilistic latent-variable models: HMMs, expectation maximisation (Baum–Welch), Bayesian inference.
- Graph operations and associative memory.
- Explicit bilinear addressing, softmax-normalised retrieval weights, and weighted reads.
- Log-linear prediction (the penalised readout) and statistical regularisation, including soft weight tying.
- Explicit feature interactions and conjunctions (e.g. element-wise products of named quantities).
- Local gradients, numerical optimisation and alternating learning. This includes local attention credit through a
  frozen readout: the chain rule across one frozen stage, alternating with the readout fit.

### Excluded from the primary architecture

- Conventional multilayer neural networks.
- Learned affine/activation hidden-layer stacks, and fixed random activation layers feeding a learned map
  (random-feature networks).
- Neural FFNs and MLPs.
- End-to-end neural backpropagation.
- Neural embedding models or transformer-derived features.
- Distillation from existing neural language models.

Neural mechanisms may exist only as **explicitly labelled experimental comparators** (the TF-ATT baselines in q-lm's
`transformer/`) and **external evaluation tools** (the J1 Llama judge, the J2 GPT-2 judge, q-lm's `tools/gram_proxy.py`,
`tools/mp_score.py`). They never feed a Q-LM model's training, features or inference.


### Public language

Say: Q-LM avoids conventional neural-network architectures and end-to-end neural training, and learns with
statistical estimation and local optimisation. It is **not gradient-free**.

| claim | defensible? |
|---|---|
| No neural-network framework required for Q-LM learning | yes (source audit of 2026-12-02) |
| No conventional multilayer neural network | yes, for the reported best architectures |
| No end-to-end backpropagation | yes |
| No learned neural-style hidden layers | yes, for the reported best architectures |
| No gradients | **no** |
| No backpropagation of derivatives whatsoever | **no** (local attention credit uses the chain rule through a frozen readout) |
| No matrices or learned parameters | **no** |

Do not claim that Q-LM cannot be represented as a neural network: many statistical models can be written in
neural-network notation. The distinction is how the mechanisms are constructed, how knowledge is represented, and
how parameters are learned.

## Architecture

Two tracks over shared formats, observability and interfaces (diagram in `README.md`):
- **Language model:** `qlm-block` (the block: inference stages, and learning in `fit`),
  `qlm-wgraph` (the working graph and its signed decoder); `qlm-grammar` holds the earlier
  grammar-induction experiments on the Q-systems language (QLM-001 to QLM-005).
- **Computation:** `qlm-alu` → `qlm-store` → `qlm-step` → `qlm-program` → `qlm-synth`, strictly
  layered. Each crate's docs say what it deliberately does not do.
  - `qlm-program` is what an acquired program IS: program graphs (the single representation),
    their rule form and executor; binding, composition and the library of acquired programs
    belong here.
  - `qlm-synth` is how programs are ACQUIRED: search, refinement, and later rule induction and
    mining of recurring structure. A separate `qlm-schema` is deferred until a second kind of
    knowledge (semantic, grammatical) shares those mechanisms.
- **Shared:** `qlm-format`, `qlm-metrics` (the working graph's own ids, budgets and constants are `qlm-wgraph::basics`, scoped to that subsystem; extract a shared crate only when real shared use appears). **Interfaces:** `qlm-python`, `qlm-cli`.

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
