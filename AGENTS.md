# qlm engine: instructions for agents

This repository is the QLM engine (published): the implementation of QLM. `chrishayuk/q-lm` is
experimentation only; its isolated Python references may verify Rust results only.
This file contains the architectural constitution and the working rules for agents.

## Architectural constitution

Read these ten rules at the start of every session and again after context compaction.
QLM aims to learn how to compute over a graph of possibilities. A graph that merely records
a prediction made elsewhere cannot meet that goal.

1. **The graph drives computation.** Read, execute, write and re-address editable working state.
   Rebuild caches from that state and the frozen model.
2. **Relationships carry meaning.** Preserve occurrence identity, direction, scope, versions and
   provenance. Equal words or values can have different referents.
   Every capability must be able to produce references consumable by other capabilities
   through the shared graph. Materialise the payload only when a consumer needs it.
3. **Possibilities coexist.** An observed token can support several interpretations. Keep
   incompatible branches separate until evidence justifies commitment.
4. **Share work.** Evaluate equivalent computations once. Preserve each witness and its
   dependencies without counting duplicate paths as independent evidence.
   Computational equivalence must never imply referential equivalence.
5. **Unresolved computation can wait.** Record what is missing and what can resume the work.
   Never invent a binding or silently switch to a different semantic path.
6. **One graph, five decisions.** Address, Extend, Select, Commit and Retain have different
   purposes. A poor immediate answer may be a valuable intermediate or a future explanation.
7. **Acquire and execute entirely in Rust.** Python is optional for creating and using models.
   Rust owns every model computation, from vocabulary and fit to generation, edits and evidence.
   Acquisition and inference use the same authoritative graph and decisions.
   Keep executable knowledge in model data. Use shared machinery
   without specialist predictors, benchmark routing or hard-coded answers.
   [Interface integrity and computational authority](docs/architecture/principles.md#public-api-and-computational-authority)
   are independent requirements for Research, Engine consumers, Pretraining, Midtraining,
   Delivery, Workbench and benchmarks. Consumers use only supported public APIs. QLM owns
   acquisition and the final predictive computation. Reproduce behaviour from the
   checkpoint in the standard runtime without the application, corpus or derived caches.
   Guardian requires separate evidence for both before any QLM-native qualification.
8. **Statistics support graph computation.** Pool scores for prediction only when later reads
   can still distinguish the necessary identities, paths and alternatives.
   No reduction may destroy distinctions required by a subsequent computation.
9. **Consolidate and delete.** Name the mechanism being replaced and the condition for removal.
   Record every temporary exception, its owner and its exit test.
10. **DEL4 learns from its own graph.** A model becomes historical only once its engine revision
    has a verified archive tag (`archive/model/*`) and its artifacts are stored outside the engine.
    `main` need not load or reproduce a historical model. `main` must load every other model,
    which today means every format 3 checkpoint, DEL4 native 1 (`d551bac5`) included. Require exact parity for declared equivalence and all unaffected
    behaviour against the PR base revision. Verify deterministic replay exactly. Never add or
    keep a path to reproduce a historical model. Measure semantic changes with causal controls,
    held-out quality, generalisation and cost. B2Y remains the benchmark to beat, run from its archive.

DEL4 acceptance includes packed alternatives, structural sharing, non-destructive updates,
deferred commitment, incremental reweighting, marginal prediction, independent retention
and pending computation.
Use the same five decisions for all of them. Remove superseded code in the same PR where practical.

The engine owner implements. The independent architecture guardian can block a regression
even when CI and benchmarks pass. Delivery decides empirical acceptance. Answer all thirteen questions in the
[PR template](.github/pull_request_template.md). CI checks for answers. Use the
[production PR checklist](docs/architecture/guardian.md#production-pr-checklist) and
[record open losses](docs/architecture/status.md#lost-identity-register).

At every major integration milestone, repeat the independent [architecture, information
loss, causal behaviour, hidden computational dependency and resource correctness reviews](docs/architecture/guardian.md#major-integration-review)
on the combined revision. Record which predictions survive removal of the relevant relationships.

## Read first: the architecture

The architecture of QLM is specified in [`docs/architecture/`](docs/architecture/README.md). Its non-negotiable rules
are in [`docs/architecture/principles.md`](docs/architecture/principles.md). Read both before changing the engine or
designing an experiment. They take precedence over convenience, and over a better score.

**Learning:** no neural networks and no backpropagation; statistical optimisation is allowed. Credit through another
component is transitional: it stays for parity until replaced, and no new mechanism may add it (principles.md §3).

In brief:
- **QLM's architecture is graph-native and neural-network-free.** It learns representations, relationships and
  executable transformations, and applies them over a working graph to produce predictions. Where the engine is today
  is in `docs/architecture/status.md`: the computation track is graph-native; the delivered language models are
  graph-mirrored (their graph path and array path give bit-identical predictions), and the migration is in progress.
- **There are two graphs with one identity.**
  - The model graph is immutable and content-addressed: it holds what was learned. Today it is a content-addressed
    manifest of named arrays, in which only capability references resolve as graph objects; a model-graph type is a
    design item.
  - The working graph is mutable, typed and bounded: it holds what the model is thinking about.
- **The cycle** is address → read → transform → **write** → re-address. Results are written to the working graph,
  where later steps can address them.
- **Capabilities** (acquired, verified, mergeable programs) are first-class, addressable parts of the model graph.
  No delivered language model uses an acquired capability yet.

**Before adding any mechanism or experiment**, answer the five questions of principles.md §5:
1. Its element.
2. Shared state: no private stores.
3. Common contracts: `Address`, `qlm_program::exec`, weighted selection.
4. Allowed learning.
5. Generality.

Otherwise it is a labelled spike and is not merged into a model, a candidate or the engine.

The [Rust-only rule](docs/architecture/principles.md#rust-only-model-lifecycle) covers
pretraining, mid-training, checkpoints and execution, including experimental candidates.
Python may curate datasets, orchestrate experiments, benchmark, report, bind Rust and verify
independently. A prototype cannot supply model parameters, semantic state or decisions, even
when Rust lacks the mechanism. Never build on `qlm.transitional`. Record removals in the
[Python debt register](docs/architecture/python-debt.md).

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
  frozen readout: the chain rule across one frozen stage, alternating with the readout fit. That credit is
  transitional (principles.md §3): it stays for parity until replaced, and no new mechanism may add it.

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
| No neural-network framework required for Q-LM learning | yes for the engine (source audit of 2026-12-02); **no** for some delivered models: the B-lineage story memory's evidence and copy step matrices were fitted with PyTorch's autodiff and Adam, used as an optimiser for one component's own loss over a frozen base, not as a network |
| No conventional multilayer neural network | yes from DEL3-B1 onwards (in B2Y the interaction block is present but all zeros); **no** for DEL1 to DEL3-A5M, whose interaction block is a learned bilinear GLU-style feed-forward layer (credit audit) |
| No end-to-end backpropagation | yes |
| No learned neural-style hidden layers | yes from DEL3-B1 onwards; **no** for DEL1 to DEL3-A5M (as above) |
| The language model's predictions depend on the working graph | **not yet** for word prediction in delivered models: graph and array paths are bit-identical. Causal tests through the composed session exist for the numeric path (editing or re-pointing a number mention changes the computed answer; 16 Dec) and, weakly, for slot edits (a slot edit moves the slot read's prediction; the slots do not carry the binding) |
| Mechanisms designed without reference to transformers | **no**: some targets come from dissecting the R0 transformer (LARQL). No transformer weights, activations or target distributions enter a QLM model |
| Attention is a different mechanism from transformer attention | **partly**: the story, copy and block reads learn query/key projections over token nodes (an attention-only function class); learned addressing over typed graph state is the target |
| No gradients | **no** |
| No backpropagation of derivatives whatsoever | **no** (local attention credit uses the chain rule through a frozen readout) |
| No matrices or learned parameters | **no** |

Do not claim that Q-LM cannot be represented as a neural network: many statistical models can be written in
neural-network notation. The distinction is how the mechanisms are constructed, how knowledge is represented, and
how parameters are learned.

## Architecture (crates)

The element-by-element specification is `docs/architecture/`; the current/transitional/target status is
`docs/architecture/status.md`. Two tracks over shared formats, observability and interfaces (diagram in `README.md`):
- **Language model:** `qlm-block` (the block's inference stages and sessions; the bounded cycle, effects, and capability
  invocation and addressing over the working graph; checkpoint sections; learning in `fit`),
  `qlm-wgraph` (the working graph: typed state, regions, sparse and dense features, and its signed decoder).
  `qlm-grammar` (the closed grammar-induction experiments QLM-001 to QLM-005 on the Q-systems language) was
  removed on 2026-12-08; it is preserved at the tag `archive/qlm-grammar-2026-12-08`.
- **Computation:** `qlm-alu` → `qlm-store` → `qlm-step` → `qlm-program` → `qlm-synth`, strictly
  layered. Each crate's docs say what it deliberately does not do.
  - `qlm-program` is what an acquired program IS: program graphs (the single representation),
    their rule form and executor; binding, composition and the library of acquired programs
    belong here.
  - `qlm-synth` is how programs are ACQUIRED: search, refinement, promotion of cycle templates (a
    functional test, not formal verification), and later rule induction and mining of recurring structure. A separate `qlm-schema` is deferred until a second kind of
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
6. **Implement model mechanisms in Rust from the first fit.** Verify equivalent changes
   against isolated references. Delete superseded production code and migrate callers in
   the same PR. Demonstrate the workflow through the Rust CLI without Python.

## Engineering rules

- **Human-only owner decisions.** Only the human owner may type an approval or block command.
  No agent (implementer, guardian or coordinator) may post either decision. Report any decision
  you did not see the owner write. Delivery must verify an independent guardian assessment at
  the same head predates approval. The shared token cannot establish authorship. See the
  [guardian risk and exit test](docs/architecture/guardian.md#protecting-the-checks).

- **Tests:** every public mechanism has unit tests for its contract, its error cases and its
  limits, plus parity or property tests where a reference exists. `cargo test`, `cargo clippy
  --all-targets -- -D warnings` and `cargo fmt --check` pass before a commit.
- **Determinism and bounds:** searches and executions take caller-supplied budgets (no defaults
  that hide limits), are deterministic, and support cancellation where they can run long.
- **Coordination:** several agents work in this workspace (rules below). Use separate worktrees and branches,
  keep stacked branches stacked, do not change another track's crates or shared interfaces
  without agreement, and bound every job (`perl -e 'alarm N; exec @ARGV' ...`).
- **Git:** commits and PRs carry no attribution trailers. Respect merge permissions.

## Coordination between agents

- **One architecture.** Every track (pre-training, mid-training, acquisition, benchmarks) builds on the
  specification in `docs/architecture/` and on the current engine `main`. All consumers use the
  supported CLI, service or public bindings. For Rust, `qlm-api` is the sole model-facing
  dependency. Consumers cannot duplicate engine mechanisms or add private state stores,
  execution engines, library formats or prediction wrappers.
- **Ownership.** One agent owns architectural convergence: engine changes and shared interfaces. Research agents own
  their experiments. Before starting an engine change, check who owns it. Two agents never implement the same
  mechanism independently.
- **Requirements, not workarounds.** When an experiment needs something the engine lacks, add it to the shared list
  of engine requirements (q-lm-arch `docs/architecture/engine-requirements.md`) and tell the owner. Do not build a
  competing mechanism in the research layer.
- **Announce and protect.** Tell the other active agents what you are about to change in a shared repository. Never
  modify, clean or rebase another agent's worktree, uncommitted files, running jobs or listed artifacts.

## Branches and worktrees

Clean up after every merge, not in periodic sweeps:
1. Fetch, and confirm the merge is on the remote `main`.
2. Confirm the branch has no unique commits left (`git log main..BRANCH`, or an identical tree for a squash).
3. Confirm the worktree has no uncommitted changes and no untracked research artifacts. Move anything worth keeping
   first.
4. Remove the worktree, delete the local branch, and delete the merged remote feature branch.
5. Remove the build output that belonged to it, and rebase or retarget the branches that depended on it.
6. Keep local `main` fast-forwarded to `origin/main`.

Never force-delete in place of these checks. Every remaining branch and worktree has a stated purpose: an open PR, an
active experiment, a frozen reference or preserved unique work.
