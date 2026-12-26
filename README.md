# qlm

**QLM is an experimental engine for a language model that learns to compute over a graph of possibilities.**
The graph holds facts, unresolved interpretations and computations that later evidence can change.
The model learns through statistical estimation and local optimisation, without conventional neural
networks or end-to-end neural training. Its operations run on a CPU. Training uses counts,
expectation maximisation, matrix factorisation and local optimisation of individual components
while their neighbours stay frozen. See the [learning constraints](docs/architecture/principles.md#3-learning-constraints-2026-12-08-tightened-the-same-day).

[CLI](docs/CLI.md) · [Workbench](docs/WORKBENCH.md) · [Roadmap](ROADMAP.md) · [Architecture](docs/architecture/README.md) · [Status and debt](docs/architecture/status.md) · [Run the Rust example](docs/architecture/occurrence-acquisition.md#reproduce-with-synthetic-data)

**Next milestone · [DEL4 Stable](ROADMAP.md#del4-stable)**. Production work is focused on correctness, shared execution and reproducibility. Transfer and native-0b fitting are paused.

## What graph-native means here

A relationship can change a prediction while the text and learned parameters
stay fixed. In the experiment below, swapping two links changed which food
the model preferred. Restoring those links restored the original predictions
in all 120 cases. This demonstrates graph-driven computation in one learned
read. How much ordinary language prediction depends on semantic relationships
remains an open question.

QLM uses arrays and statistical weights to score alternatives. The architectural
test is whether later computations can still address the right occurrence,
interpretation and supporting evidence. Some reads still rely on word equality
or allocation order. The [stabilisation plan](ROADMAP.md#stabilisation-first)
covers those limits and the correctness findings from the latest review.

### How QLM uses Knotrail

[**Knotrail**](https://github.com/chrishayuk/knotrail) is an embedded Rust
dependency of QLM. For ordinary occurrence and prepared slot reads using
`Walk`, Knotrail visits the paths in order. QLM scores the edges,
decides which evidence qualifies and keeps the identity of each occurrence.
For example, a word excluded from the answer can still lead to useful evidence.

Alongside [ordered traversal](docs/architecture/walk-rows.md), Knotrail
indexes outgoing relationships by source slot and incoming relationships by
destination arrival order on each working-graph node. Repeated uses
retain separate positions, even when the source and destination are identical.
Knotrail follows directed chains, checks proposed dependencies for cycles
and journals reversible typed writes. QLM defines sentence membership,
which edges carry dependencies, which changes are legal and how to reverse
them. QLM owns the live graph, replay and checkpoint format. The
[migration register](docs/architecture/knotrail.md) tracks what can move next
and the tests required before removing each local implementation.

## Native relational acquisition

On 20 December 2026, QLM acquired nine rules and one veto from 64 raw stories,
saved them in a format-3 checkpoint and ran them in a fresh process. On the
120 development cases it preferred the expected answer over the paired alternative
104 times. The expected answer was the unique top prediction across the entire
vocabulary 88 times. Redirecting the relevant links produced 88 strict reversals.

This [bounded experiment](docs/architecture/occurrence-acquisition.md#20-december-2026--native-relational-acquisition)
used an empirical prior. A separate synthetic test shows that the same read can
work alongside a native language model and exact memory. The next test is whether
the model can add a procedure to a pretrained checkpoint while retaining existing
language skills. The first obstacle is a single word, `plum`, missing from both
pretrained vocabularies.

## One graph, five decisions

| Decision | What the model must learn |
|---|---|
| Address | Which occurrences and relationships matter here? |
| Extend | Which possibilities deserve more computation now? |
| Select | What should influence the next prediction? |
| Commit | Which conclusions have enough support to settle? |
| Retain | Which alternatives and dependencies might matter later? |

The [architectural constitution](AGENTS.md#architectural-constitution) governs all five decisions.
The [architecture guide](docs/architecture/README.md) describes the machinery and the
[review criteria](docs/architecture/guardian.md) explain how to test it. B2Y remains the frozen
behavioural reference with its own engine. DEL4 may break API and checkpoint compatibility.
The [architectural reset](docs/architecture/principles.md#del4-architectural-reset) requires each
replacement to remove its predecessor. See the [implementation status and registers](docs/architecture/status.md).

## What runs today

- **Token prediction.** Each sentence, story or composed session writes each token as a Token node on its working graph
  (`qlm-wgraph`). The block's attention addresses those nodes, and its value reads come from their rows. The token
  array session exists only in parity tests. Use `Session::new(model, policy, max_tokens)` in Rust or
  `BlockModel.session(max_tokens=n)` in Python. [Migration and limits](docs/architecture/state.md#incremental-session-migration).
- **Capabilities.** They live in the checkpoint (`capabilities/1`, with promotion provenance), appear as Capability
  nodes, and can be addressed by a counted table (`capability-address/1`). The composed numeric
  read does not yet use that table to choose newly admitted capabilities.
- **The cycle.** A bounded cycle (`qlm_block::cycle`) runs address → transform → write → re-address over
  capability, semantic-effect, dense and distribution-valued transforms, under caller budgets. A composed session's
  prediction is one ordered list of distribution steps on that cycle: exact memory, mask evidence, the slot read,
  the open vocabulary (spelling), the computation reads (numeric and Boolean), the provenance-weighted evidence read
  and the gated copy read. A native exact mixture can also run a terminal acquired occurrence read. The numeric read uses graph mentions for marked segments. It still parses
  open segments and can fall back to text when it cannot store a closed segment.
- **Admission.** A caller can say which earlier sentences each story reader sees, by their origin: given text or the
  model's own output.
- **Still transitional.**
  - The base story session (token history, first-pass states, role filters, story context and counts) uses
    caches checked against Token nodes in debug builds. The token array read path remains available for parity.
  - Slot, value and spelling prediction now use the composed document. The old standalone
    APIs were removed. See [caller migration](docs/SECTIONS.md#slot-and-value-reads).
    `SpanCopySession` was retired on 14 Dec 2026 (tag `archive/span-copy-2026-12-14`).
  - The cycle runs numeric derivations. The numeric read retains its own scoring policy and lexical gate.
  - Supplied rules remain (for example the slot read's `SlotRules`).
- **Expression and commitment.** A said number's `expresses` edges reach every Result that produced it, committed
  or not; saying never commits. (Fixed by #128; DEL3-B2, frozen before it, links committed Results only:
  [`docs/architecture/status.md`](docs/architecture/status.md#fixed-expression-was-tied-to-commitment-128).)
- **Not yet safe to deliver.** Execution contracts are checked where the numeric read applies a checkpoint's
  acquired capabilities, but not on the cycle or `invoke` paths, and the supplied operations have no contracts; so
  no delivered model contains acquired programs ([`docs/architecture/capabilities.md`](docs/architecture/capabilities.md#validated-domains-built-in-part)).

Details and what comes next: [`docs/architecture/status.md`](docs/architecture/status.md). Measured speed:
[`docs/benchmarks/ENGINE-BASELINE.md`](docs/benchmarks/ENGINE-BASELINE.md).

It is a research engine. It is **not** a competitive language model: Q-LM's best TinyStories
model is still short of a small transformer trained on the same data, and its stories are not
yet coherent.

## Quick start

Build the current research engine from a checkout with Rust and Cargo. These tests
exercise acquisition, checkpoint reload, combined prediction and graph edits.

```sh
cargo test --locked -p qlm-cli --test occurrence
cargo test --locked -p qlm-block --test native_write acquired_read_composes
cargo build --release --locked -p qlm-cli
printf 'Lily has 3+5 apples. π × 2' | target/release/qlm source-check 128
```

The last command reconstructs the input. It tests the standalone UTF-8 probe.
The [acquisition walkthrough](docs/architecture/occurrence-acquisition.md) includes
a complete training and inference example.

### Published Python package

Python 3.11 or later, on macOS (Apple Silicon), Linux (x86_64) or Windows:

```
pip install qlm-engine
```

```python
>>> import qlm
>>> model = qlm.load("fr")        # downloads a published TinyStories model once, and verifies its hash
>>> text = "the dog wanted to play with the cat , so the dog ran to the"
>>> model.predict(text, top=3)
park 11.01%  store 3.49%  kitchen 2.46%
>>> model.predict(text, top=3, attend="dog")      # force all of attention onto "dog"
cat 21.59%  dog 8.68%  little 3.55%
```

The package is `qlm-engine` on PyPI and is imported as `qlm` (the PyPI name `qlm` is an unrelated project).
[`python/examples/attention_by_hand.py`](python/examples/attention_by_hand.py) writes one prediction out step by
step: scores, softmax, read, readout. Every step from the video *I Rebuilt AI Attention to Understand How It
Works* is in
[transformer-series](https://github.com/chrishayuk/transformer-series/blob/main/studies/01-attention/REPLICATE.md).
The `qlm` command is a prebuilt binary on the [releases page](https://github.com/chrishayuk/qlm/releases).

### Other engine features and historical examples
- **WG-001's token-occurrence graph (`qlm trace`, `qlm lift`; a closed experiment, kept as a historical
  demonstration and separate from current-model inference, which is `qlm run`, `qlm story` and `qlm block`):** a node per token occurrence, typed sparse
  features, an inverted index, learned addressing (query and key types with lift tables), bounded writes, and
  read-outs. This is **not** the typed working graph of
  [`docs/architecture/state.md`](docs/architecture/state.md) (entities, quantities, results, regions, effects),
  which the composed session and the computation reads use.
- **Statistical learning:** lift counting, and an HMM of contextual roles (forward pass,
  parallel Baum-Welch).
- **The embedding-native block (FBLOCK):** embeddings, bilinear addressing with distance
  bands and optional query-dependent band offsets, a configurable attention (candidates,
  selection, weighting: damped, unit-sum, softmax or uniform), read routes (the fitted
  threshold rule, matched slots, explicit routes), weighted reads, an
  associative key-value memory and a linear-softmax readout, loaded from an immutable
  checkpoint. Every run is traced, and **counterfactual replay** re-executes only what an
  intervention invalidates (a read slot, a memory key or value, a decoder column). Any
  prediction can be **explained** stage by stage: each earlier word's score by term, the
  weights, the read, each word's logit by part, and the prediction with the read removed.
- **Model checkpoints:** an immutable, hash-verified format (manifest, vocabulary, `.npy`
  arrays). The engine reads and writes native format 3. Experimental arms can share
  one exact fitted base.
- **Observability:** mergeable metrics, a standard capability breakdown, run directories
  that can be watched from outside while a run is going, and verified per-pass computation
  traces.

The research behind it lives in [`q-lm`](https://github.com/chrishayuk/q-lm). Its Python
code is the engine's reference implementation: the working graph is bit-identical to it,
the HMM matches it to 1e-12, and the embedding-native block matches it to 1e-12 (memory-
dependent values to the reference's own measured floor) with identical routes and memory
selections ([`docs/PARITY.md`](docs/PARITY.md)).
- The reference revisions cited in the parity contract and the traces are published in
  `chrishayuk/q-lm`, so the parity tests and the trace reproduction run from public code.

Design: [`docs/DESIGN.md`](docs/DESIGN.md) (principles, observability, crates, phases). Status: [`docs/architecture/status.md`](docs/architecture/status.md) (what is current, transitional and target).

## Architecture

> QLM learns representations, relationships and executable transformations. It addresses and applies those
> transformations over a working graph to produce predictions.

The specification, element by element, is [`docs/architecture/`](docs/architecture/README.md):
- principles;
- representation;
- state (an immutable model graph, today a content-addressed checkpoint of named arrays, and a typed working graph);
- addressing;
- transformation;
- capabilities;
- readout;
- learning;
- processes;
- code;
- status.

What follows describes the crates as they are today. Several mechanisms in `qlm-block` are transitional; see
[`docs/architecture/status.md`](docs/architecture/status.md).

Rust owns model mechanisms. Python provides optional bindings and experiment tooling. Two tracks
share the formats, observability and interfaces: the **language model** and **computation**
(executable knowledge acquired from examples).

```
 research layer (Python, chrishayuk/q-lm)  experiments, task generators, analysis, references (Z3 learner, Lean proofs), comparators
 ──────────────────────────────────────── import qlm (qlm-python) · qlm CLI ─────────────────────────────────────────────
 language model                                                │ computation
 qlm-block    represent → address → route → read → transform   │ qlm-synth    acquire programs from examples: exact-execution
              → decode; trace + replay; contextual-role HMM    │              search, counterexample refinement, effect
              token_graph/: Token nodes; attention as Address  │              acquisition; promotion of cycle templates
              cycle/: bounded cycle over invoke, effect,       │ qlm-program  acquired programs as data: program graphs, their
              dense transforms; effects/: entity state         │              rule form and exact executor, traced calls,
              model_library, capability_address/: checkpoint   │              templates, the capability JSON store form
              capabilities and their counted addressing        │ qlm-step     atomic, budgeted, traced instructions; replay
              fit/: attention credit, value tables, Baum-Welch │ qlm-store    registers and addressable memory, atomic writes
 qlm-wgraph   working graph: typed nodes, regions, sparse and  │ qlm-alu      exact values and operations, explicit errors
              dense features, addressing, writes, lifts;       │
              signed log-linear decoder                        │
 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 shared       qlm-format (immutable checkpoints) · qlm-metrics (metrics, run directories)
 interfaces   qlm-python (import qlm) · qlm-cli (the qlm command)
```

`qlm-wgraph` supplies borrowed rows to `knotrail::visit`. The dependency runs
in process. It requires no database server, extra Python package or checkpoint conversion.

**Where code goes** (the rules for both tracks; see `AGENTS.md`):
1. **Machinery in Rust, knowledge as data.** Qualified mechanisms live here; what a model learns
   (checkpoints, lift tables, acquired programs) is loaded and stored as data, never compiled
   into Rust functions.
2. **Nothing task-specific in a crate.** Tasks, examples and expected answers live in tests,
   fixtures or the research layer.
3. **A crate is an architectural responsibility, not a technique.** Sub-concerns are modules; a
   new crate needs a real dependency boundary.
4. **One implementation per mechanism.** Optimisations must preserve the same semantics.
   A parity test alone cannot justify maintaining a superseded implementation.
5. **Small files** (aim under ~500 lines), split by concern, and **names that say what**, with
   no name meaning two things across the workspace.
6. **Rust owns the complete model lifecycle.** Python may orchestrate, prepare data, report
   and verify results independently. See the [remaining dependencies](docs/architecture/python-debt.md).

**The code is laid out as the architecture.** In `qlm-block`, each stage of the block is a
module with its own type, and the model is their composition:

| stage | module | type | computes |
|---|---|---|---|
| represent | `embed.rs` | `Embeddings` (dense or sparse) | e(token) |
| address | `address.rs` | `Addressing`, `Relevance` | s(t, j) = (q M) . k_j + bb[band] + q . qb[band] |
| route | `route.rs` | `Slot`, `Route`, `Policy` | which earlier nodes are read, with what weight |
| read | `read.rs`, `token_graph/read.rs` | `ReadPath` | r = Σ weight · e(node), from the token array or from the Token nodes' rows (`Graph::read_dense`) |
| transform | `memory.rs` | `Memory`, `Activation` | f = Σ w v over the nearest keys of [e; r] |
| decode | `readout/` | `Readout` (+ its objective in `readout/linear.rs`) | softmax(x W) |
| provenance | `provenance.rs` | `Provenance`, `Intervention`, `Counterfactual`, `Stage` | what ran, and what an intervention invalidates (`Model::intervene`; Python's `BlockModel.replay`) |
| composition | `model/mod.rs` | `Model`, `Arm` | runs the stages; loads a checkpoint |
| inspection | `explain.rs` | `Explanation`, `Candidate` | one prediction, stage by stage, from the engine's own functions |
| graph tokens | `token_graph/` | `TokenGraph`, `BlockAttention` | Token and Sentence nodes with their rows; the block's attention as an `Address` over them |
| cycle | `cycle/` | `run_cycle`, `Transform`, `GoalTest` | address → transform → write → re-address over invoke, effect and dense transforms, with beams, budgets and regions |
| effects | `effects/` | `current_state`, `apply_versions_counted` | versioned entity state and Event nodes |
| capabilities | `model_library.rs`, `invoke/`, `capability_address/` | `ModelLibrary`, `Invocable`, `CapabilityAddress` | capabilities from the checkpoint, invoked on graph operands, addressed by a counted table |

Attention routing and memory lookup share one selection rule (`address::top_k`).

**Acquisition.** Implement model learning and optimisation in Rust from the first fit.
Apply the [learning constraints and Rust-only rule](docs/architecture/principles.md).
See the [current Rust acquisition workflow](docs/architecture/occurrence-acquisition.md) and the [19 December audit](docs/architecture/native-acquisition.md).

## CLI and Workbench

Use the [CLI walkthrough](docs/CLI.md) to acquire a model, reload it and inspect a prediction.
QLM Workbench is a macOS app for chatting with QLM checkpoints. No language model is published
for it: it ships with a small built-in test model only, so you need a checkpoint you fit yourself to
chat with a model of your own. Every reply comes from the bundled engine, or from one you start
yourself on this Mac with `qlm serve`, through its local HTTP API. On a Mac with Apple silicon and
macOS 14 or later, install it with:

```sh
curl -fsSL https://github.com/chrishayuk/qlm/releases/download/workbench-v0.2.0/install.sh | bash
```

The script checks that the download is intact and is this release's: it compares it with the SHA-256
published in the same [release](https://github.com/chrishayuk/qlm/releases/tag/workbench-v0.2.0) and
verifies the app's ad-hoc signature. These checks do not show who made it: the app is not notarised.
It installs the app in `~/Applications`. Choose your own checkpoints under **Models**, or connect to an
engine you run with `qlm serve`. See the [Workbench guide](docs/WORKBENCH.md) and the [app's README](apps/workbench/README.md).

### Historical WG-001 demonstration

The `trace` and `lift` commands run WG-001's token-occurrence graph (a closed experiment, not the typed working graph) on your own
sentence, with one learned operation and its counted lift table built in (WG-001's (w, w) model: 300 TinyStories
stories, 40,182 pairs; `crates/qlm-cli/data/NOTICE.md`). It needs only Rust.

Prebuilt binaries (from v0.2.0; macOS arm64, Linux x86_64, Windows x86_64), or build from source:

```
curl -LsSf https://github.com/chrishayuk/qlm/releases/latest/download/qlm-aarch64-apple-darwin.tar.gz | tar xz      # macOS arm64
curl -LsSf https://github.com/chrishayuk/qlm/releases/latest/download/qlm-x86_64-unknown-linux-gnu.tar.gz | tar xz  # Linux x86_64
# Windows: qlm-x86_64-pc-windows-msvc.zip from the same release
cargo install --git https://github.com/chrishayuk/qlm --tag v0.2.2 qlm-cli                                       # from source

# historical demonstration (WG-001, closed; not the delivered model):
qlm trace "a girl named lily saw a cat ." --read after
qlm trace "a girl named lily saw a cat ." --read word --passes
qlm lift . named
```

```
graph   9 nodes: a girl named lily saw a cat . END

pass at node 8 (END), predicting the next word
  finds     node 2 named      lift 9.294  score 8.294
  strength  8.294 / (8.294 + 1) = 0.892
  reads     lily       the word after node 2, weight 0.892

predicts  lily 89.3%
```

`trace` reproduces `traces/golden-find-not-read.json` exactly (`crates/qlm-cli/tests/golden.rs`).
`lift` shows what was counted: at a sentence end, the word that followed an earlier "named" was the
next word 9.29 times as often as usual. This is one operation of Q-LM, not the whole model.

## The embedding-native block from the command line

`qlm block` runs a FBLOCK checkpoint (written by the research layer, `q-lm/v6/ckpt.py`) without
Python:

```
qlm block inspect  CKPT                                   # configuration, provenance, parameters
qlm block predict  CKPT "once upon a time , there was a little" --top 6
qlm block explain  CKPT "the dog ran to the" --top 5      # one prediction, stage by stage
qlm block explain  CKPT "the dog ran to the" --attend 2   # ... with attention replaced: weight 1 on word 2
qlm block trace    CKPT "a girl named lily saw a cat ."   # per token: bits, reads, memory keys
qlm block score    CKPT sentences.txt --tokens bits.txt  # one thread; per-token log2 costs, full precision
qlm story score    CKPT stories.txt --max-tokens 2000  # one sentence per line, a blank line between stories
qlm story generate CKPT --max-tokens 2000 --prompt "first sentence . | second ." --sentences 3
qlm run            CKPT requests.jsonl                 # a whole composed model, one JSON request per line
qlm block generate CKPT --prompt "once upon a time" --seed 1 --samples 4   # reproducible
qlm block bench    CKPT --sentences 500                    # session, Fast and parallel throughput
```

For the sentence-level block examples, text is normalised as the training data was (lowercase, word and punctuation tokens; `<unk>`
stays one token, so prepared text scores as in the research layer). A block prefix starts one sentence. The composed runner uses the checkpoint’s own text policy.

**Published checkpoints** are fetched and verified with `qlm pull NAME` (`checkpoints.json`
lists them; an entry without a URL is not published yet). The archive's sha256 is checked, and
the unpacked checkpoint is opened, which verifies every file and its id. It lands in `./NAME`:

```
qlm pull fr                       # then: qlm block predict fr "once upon a time" --top 5
```

**`explain`** shows the computation behind one next-word prediction, from the engine's own
functions (`Model::explain`; its contract tests check every stage against the engine):
- **where to look:** every earlier word's score, as content (q M k) + distance (the part that
  depends only on the distance band) + by-query (how this query word shifts the band's
  preference), and its attention weight;
- **what it reads:** the weighted blend of those words' vectors, and the words closest to it;
- **how it is used:** each top word's logit as current word + read + bias, plus each role
  block's part for checkpoints with role blocks (FR: occurrence and attended);
- **without the read:** the same position with the read set to zero, recomputed through the
  readout (an intervention, not a subtraction). An attended role block reads through the same
  route, so it reads nothing too (its input u = 0); route-independent blocks are unchanged.
- **`--attend J`:** an intervention on attention (`Model::explain_with_route`): the engine's
  route is replaced by weight 1 on earlier word J (1-based, as printed), and the read, the
  attended role block and the prediction are recomputed; the un-intervened prediction is printed
  for comparison. The scores are still the engine's.

On the learned-attention checkpoint of ATTENTION-SCALE-001 (BC-100k, in `q-lm/ckpt`; select
4.6474 bits, reproduced by `qlm block trace` over the whole select split):

```
$ qlm block explain ckpt/fblock-F1-100k-att-learnBC "the dog wanted to play with the cat , so the dog ran to the" --top 3
  ...
what it reads   the weighted blend of those words' vectors (length 0.515)
  closest words to the blend (cosine): ran 0.61, hopped 0.59, to 0.59, could 0.58, walked 0.58, would 0.57

next word       logit = current word + read + bias
  word               p   current     read     bias  without read
  park           9.88%   +12.310   +5.679  -16.024         0.07%
  boat           2.57%   +12.262   +1.940  -13.582         0.79%
  store          2.50%   +10.580   +3.802  -13.791         0.12%
  with the read removed (state recomputed with r = 0): little 8.39%, bird 3.34%, end 3.07%
```

`crates/qlm-cli/tests/block_bc.rs` pins these numbers; it runs when `QLM_BC_CKPT` points at
the checkpoint and is skipped otherwise:

```
QLM_BC_CKPT=../esoteric/q-lm/ckpt/fblock-F1-100k-att-learnBC cargo test -p qlm-cli --test block_bc
```

## Layout

For the local Rust API, Workbench JSON-RPC and the OpenAI-compatible HTTP subset, see the [local API guide](docs/LOCAL-API.md).

```
crates/qlm-wgraph   working graph: basics.rs (ids, values, budgets, py_sum), node.rs, ops.rs, lift.rs, graph.rs, state.rs (typed state),
                    region.rs (scoped regions), dense.rs and dense_address.rs (dense node features), typed_features.rs,
                    decoder.rs (signed log-linear decoder) (+ synthetic data, benches)
crates/qlm-format   immutable checkpoints (manifest, vocabulary, .npy), verified on open
crates/qlm-block    the embedding-native block: one module per stage (readout/ with its objective),
                    trace, replay, explain, the HMM of contextual roles; story/ and compose/ (sessions
                    over one working graph per document); token_graph/; cycle/, invoke/, effects/;
                    model_library.rs, capability_address/, sections/ (checkpoint sections); fit/
                    (learning over a frozen model: attention, value tables, Baum-Welch) (+ bench_data, benches)
crates/qlm-metrics  metrics.rs, roles.rs, run.rs (watchable run directories)
crates/qlm-python   Python bindings, one module per bound area: import qlm
crates/qlm-api      shared checkpoint execution and document inspection
crates/qlm-server   local stdio and loopback HTTP transports
crates/qlm-cli      the qlm command: WG-001's token-occurrence graph (closed experiment, built in) and qlm block (a checkpoint)
crates/qlm-alu      exact values (integers, rationals, booleans, references, unknowns) and operations
crates/qlm-store    register file and addressable memory, read-only registers, atomic batched writes
crates/qlm-step     atomic budgeted instructions (READ WRITE APPLY HALT), traces, replay, text forms
crates/qlm-program  program graphs (graph.rs), their rule form and executor (rules.rs, exec.rs with traced calls), templates
                    (template.rs), capabilities and their JSON form (capability/), effects (effect/); parity fixtures
crates/qlm-synth    task.rs space.rs eval.rs search.rs exact.rs refine.rs: acquisition from examples; term.rs observe.rs enumerate.rs: terms,
                    bottom up; effect/: effect acquisition; compose/: promotion of cycle templates; import.rs: library import
python/bin          qlm_watch.py (watch a run from outside), qlm_trace.py (a verified native trace), qlm_run_checkpoint.py,
                    qlm_trace_vocab.py, qlm_write_sections.py
traces/             verified golden traces (see traces/README.md)
python/tests        parity with the Python reference (graph, HMM, block)
python/bench        engine against reference on real data (JSON results in bench/results/)
```

## Install

**The Python package** is published on PyPI as `qlm-engine` and imported as `qlm` (the PyPI name `qlm` is an
unrelated project):

```
pip install qlm-engine
python -c "import qlm; print(qlm.__version__)"
```

**Building from source with Knotrail.** Cargo fetches the exact
[Knotrail 0.6.0 commit](https://github.com/chrishayuk/knotrail/commit/32e9cc0c66f5e178f0288dcacf815edda4108015)
pinned in the [workspace manifest](Cargo.toml) and [Cargo.lock](Cargo.lock).
For an offline build, run `cargo fetch --locked` from the checkout while
connected, then `cargo test --locked --offline -p qlm-wgraph -p qlm-block`. Optional
Knotrail features are disabled.

**From source.** Prerequisites:
- Rust (stable, 2021 edition; tested with 1.98);
- Python 3.11 or later, with numpy;
- [maturin](https://www.maturin.rs) 1.7 or later.

```
git clone https://github.com/chrishayuk/qlm && cd qlm
python3 -m venv --system-site-packages .venv
.venv/bin/pip install maturin numpy
make build        # builds the Rust crates and installs `import qlm` into .venv
make test         # Rust contract tests (no data needed)
make bench        # criterion microbenchmarks on synthetic stories (no data needed)
```

**Needing the research repository and its TinyStories data** (`q-lm/data/ts`, prepared by
`q-lm/tools/ts_prep.py`; set `RESEARCH=` or `QLM_RESEARCH=` to its path):
- `make parity`: engine against the Python reference;
- `make bench-py`: engine against the reference on real data;
- `python/bin/qlm_trace.py`: reproduce a trace.

## Build and test (all targets)

```
python3 -m venv --system-site-packages .venv
make build        # maturin develop --release into .venv
make test         # Rust contract tests
make parity       # graph: bit-identity with q-lm/v4/wgraph.py; HMM: to 1e-12 with v5/hmm.py;
                  # block: routes, memory, logits, counterfactuals with v6/fblock.py and v6/t2r1.py
make watch RUN=d  # watch a run directory from outside
make bench        # criterion microbenchmarks on synthetic stories
make bench-py     # engine against the reference on TinyStories (graph and block)
make qualify      # every check before a release: Rust, Python, parity, checkpoints, timing against main, determinism
```

`make qualify` needs the research checkouts and reference checkpoints named at the top of `scripts/qualify/run.py`. Its timing is
meaningful only on a quiet machine; `scripts/qualify.sh --skip perf` runs the rest.

## Python

```python
import qlm

lift = qlm.count_lift(stories, [], [], "w", "w", cls, end)            # learn (w, w) addressing
prog = qlm.Program([["w", "w", "succ"]], [lift], cls, end, p_uni=p_uni)
probs = prog.story_probs(flat_stories)                                # all stories, in parallel
g = prog.graph()                                                      # one story, step by step
g.add(tok); dist, rest = g.dist()

hmm = qlm.Hmm(pi, A, E)                      # contextual roles (numpy arrays)
lls = hmm.baum_welch(sentences, iters=10)    # parallel, deterministic
post, probs = hmm.forward(token_ids)         # role posteriors (T x K), token probabilities

# the embedding-native block, from a checkpoint written by q-lm/v6/fblock_ckpt.py
blk = qlm.BlockModel("ckpt/fblock-F3-10k")         # verified: format, hashes, id
o = blk.run(seq)                                   # routes, states, memory keys, logits, logp
e = blk.evaluate(dev_seqs)                         # parallel: nats, bits, coverage, reads, mass
e = blk.evaluate(dev_seqs, ("matched", M2, bb2))   # T0's slots, ranked by another relevance
sw = blk.slot_sweep(fit_seqs)                      # every slot x every alternative occupant
rp = blk.replay(seq, [("slot", t, 0, j)])          # recompute only what the change invalidates

# ask the engine for its state instead of rebuilding it (python/tests/test_native_state.py)
blk.roles()                                        # role blocks: kind, P, mu, scl, table / HMM
u = blk.role_inputs(seq)                           # per block: HMM posteriors / table reads (T x K)
g = blk.role_features(seq)                         # (u P - mu) * scl, the states' role columns
s = blk.session()                                  # incremental: equals run() bit for bit
lp = s.push(tok); z, route = s.next_logits(); s.role_state(); s.sample(u01)
Z = qlm.linear_logits(X, W)                        # readout forward map (also linear_log_probs)
alpha, starts = step.weights(p)                    # AttentionStep: per-pair attention weights
qlm.ENGINE_REVISION                                # recorded in checkpoint provenance

# stories: the block per sentence, story memory across sentences (qlm-block::story)
blk.story()                                        # the story memory (params, status), or None
ss = blk.story_session(max_tokens=2000)            # a story token by token over Token nodes; END closes a sentence
lp = ss.push(tok); ss.next_log_probs(); ss.sample(u01); ss.reset()
x = ss.readout_input()                             # the vector the readout multiplies (state + story read)
i = ss.inspect()                                   # that position's reads: candidates, scores, routes, contributions
for b in blk.story_features(stories, max_rows=20_000, threads=4):  # the same for a corpus, in bounded batches
    b["x"], b["base"], b["reads"]["primary"]       # states and each read apart, for fitting on a frozen model
gen = blk.story_session(2000, admission={"story_read": {"observed": "all", "statistical": 1},  # what each reader sees
                                         "memory": {"observed": "all"}})     # of earlier sentences, by origin
gen.push_unscored(tok, "observed"); gen.push(tok, "statistical")             # given text; sampled text
lps = blk.score_stories(stories, max_tokens=2000)  # full path, parallel; equals the session
sec, arrays = qlm.story_section(params, stop, classes, 64, trigger_csr, signed_csr, "exploratory")

m = qlm.Metrics()                            # sums only: merges exactly across workers
m.add_tokens(bits, positions, ranks, is_end, seen_before, ref_bits=ref)
print(m.report("model vs reference"))
run = qlm.Run("runs/x", {"model": "block-s1"})   # watchable from outside
run.event("iteration", {"dev_bits": 5.94}); run.status({"stage": "training"}, metrics=m)

# capabilities, effects and the cycle: qlm.capabilities (examples in python/tests/test_cycle.py,
# test_effects.py, test_promote.py, test_capability_address.py)
from qlm.capabilities import run_cycle, apply_effect, promote_template, fit_capability_address
```

## Watching a run

A run directory has `events.jsonl` (appended and flushed per event) and `status.json`
(replaced atomically). From any terminal, or any machine that can see the directory:

```
python3 python/bin/qlm_watch.py RUN_DIR          # live view, redraws every 2 s
python3 python/bin/qlm_watch.py RUN_DIR --once   # one snapshot
```

Metrics are kept as sums (`qlm.Metrics`), so shards and workers merge exactly.

## Traces

`Graph.tracing = True` records each pass of the working graph: what it addressed, what it
read, what it wrote. Recording never changes the computation (a contract test checks that
probabilities are bit-identical). `python/bin/qlm_trace.py` produces a trace verified
against the Python reference; [`traces/README.md`](traces/README.md) has the golden example
(FIND is not READ) and how to reproduce it.
