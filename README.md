# qlm

**An experimental graph-native language model engine and statistical learning runtime.**

qlm runs the computation of Q-LM, a language model learned without neural networks or
backpropagation: by counting, EM and selection by held-out gain. It is a research engine. It
is **not** a competitive language model: Q-LM's best TinyStories model is still well short of
a small transformer trained on the same data, and its stories are not yet coherent.

What it runs today:
- **The working graph:** a node per token occurrence, typed sparse features, an inverted
  index, learned addressing (query and key types with lift tables), bounded writes, and
  read-outs.
- **Statistical learning:** lift counting, and an HMM of contextual roles (forward pass,
  parallel Baum-Welch).
- **The embedding-native block (FBLOCK):** embeddings, bilinear addressing, read routes
  (the fitted threshold rule, matched slots, explicit routes), weighted reads, an
  associative key-value memory and a linear-softmax readout, loaded from an immutable
  checkpoint. Every run is traced, and **counterfactual replay** re-executes only what an
  intervention invalidates (a read slot, a memory key or value, a decoder column).
- **Model checkpoints:** an immutable, hash-verified format (manifest, vocabulary, `.npy`
  arrays) written by the research layer and read by the engine, so experimental arms share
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

Design: [`docs/DESIGN.md`](docs/DESIGN.md) (principles, observability, crates, phases).

## Architecture

The engine is layered: stable computational primitives in Rust, experiments in Python.

```
 research layer (Python, chrishayuk/q-lm)   experiment design, credit assignment, refits, optimisers
 ───────────────────────────────────────── import qlm (qlm-python) ──────────────────────────────────
 qlm-block    represent → address → route → read → transform → decode,  trace + replay
 qlm-graph    working graph: typed sparse features, inverted index, addressing, writes, lifts
 qlm-train    statistical learning: HMM of contextual roles (parallel Baum-Welch)
 qlm-decode   decoders: signed log-linear (Newton fitting), linear-softmax objective/gradient
 qlm-format   immutable checkpoints: hashed manifest, vocabulary, .npy arrays
 qlm-metrics  mergeable metrics, capability breakdown, watchable run directories
 qlm-core     ids, budgets, smoothing constants, numerical contracts (py_sum)
 qlm-cli      the qlm command (trace a sentence through the working graph)
```

**The code is laid out as the architecture.** In `qlm-block`, each stage of the block is a
module with its own type, and the model is their composition:

| stage | module | type | computes |
|---|---|---|---|
| represent | `embed.rs` | `Embeddings` (dense or sparse) | e(token) |
| address | `address.rs` | `Addressing`, `Relevance` | s(t, j) = (q M) . k_j + band bias |
| route | `route.rs` | `Slot`, `Route`, `Policy` | which earlier nodes are read, with what weight |
| read | `read.rs` | | r = Σ weight · e(node) |
| transform | `memory.rs` | `Memory`, `Activation` | f = Σ w v over the nearest keys of [e; r] |
| decode | `readout.rs` | `Readout` | softmax(x W) |
| provenance | `trace.rs` | `Trace`, `Intervention`, `Stage`, `Replay` | what ran, and what an intervention invalidates |
| composition | `model.rs` | `Model`, `Arm` | runs the stages; loads a checkpoint |

Attention routing and memory lookup share one selection rule (`address::top_k`).

**Division of labour.** The engine provides operations, traces and counterfactual
execution. It does not decide how the model learns: credit assignment, refits and learning
policies stay in Python until they are established. The research layer can drive an
optimiser (SciPy's L-BFGS) with the engine's objective and gradient
(`qlm.linear_nll_grad`).

## Run it: `qlm`

The `qlm` command runs the working graph on your own sentence, with one learned operation and
its counted lift table built in (WG-001's (w, w) model: 300 TinyStories stories, 40,182 pairs;
`crates/qlm-cli/data/NOTICE.md`). It needs only Rust.

```
cargo install --git https://github.com/chrishayuk/qlm --tag v0.1.0 qlm-cli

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

`qlm block` runs a FBLOCK checkpoint (written by `q-lm/v6/fblock_ckpt.py`) without Python:

```
qlm block inspect  CKPT                                   # configuration, memory, provenance
qlm block predict  CKPT "once upon a time , there was a little" --top 6
qlm block trace    CKPT "a girl named lily saw a cat ."   # per token: bits, reads, memory keys
qlm block generate CKPT --seed 42 --samples 4              # incremental sampling, reproducible
qlm block bench    CKPT --sentences 500                    # session, Fast and parallel throughput
```

Text is normalised as the training data was (lowercase, word and punctuation tokens, `<unk>`).

## Layout

```
crates/qlm-core     types, budgets, constants, Python-compatible summation
crates/qlm-graph    working graph: node.rs, program.rs, lift.rs, graph.rs (+ synthetic data, benches)
crates/qlm-train    HMM contextual roles: forward pass, parallel Baum-Welch
crates/qlm-decode   signed.rs (signed log-linear decoder), linear.rs (linear-softmax objective)
crates/qlm-format   immutable checkpoints (manifest, vocabulary, .npy), verified on open
crates/qlm-block    the embedding-native block: one module per stage, trace and replay (+ synth, benches)
crates/qlm-metrics  metrics.rs, roles.rs, run.rs (watchable run directories)
crates/qlm-python   Python bindings, one module per crate: import qlm
crates/qlm-cli      the qlm command: trace a sentence, look up a lift (WG-001 model built in)
python/bin          qlm_watch.py (watch a run from outside), qlm_trace.py (a verified native trace)
traces/             verified golden traces (see traces/README.md)
python/tests        parity with the Python reference (graph, HMM, block)
python/bench        engine against reference on real data (JSON results in bench/results/)
```

## Install

**Prerequisites:**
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

**Needing the research repository and its TinyStories data** (`q-lm/data-ts`, prepared by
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
```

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
f, g = qlm.linear_nll_grad(X, y, W)                # readout objective + gradient (for L-BFGS)

m = qlm.Metrics()                            # sums only: merges exactly across workers
m.add_tokens(bits, positions, ranks, is_end, seen_before, ref_bits=ref)
print(m.report("model vs reference"))
run = qlm.Run("runs/x", {"model": "block-s1"})   # watchable from outside
run.event("iteration", {"dev_bits": 5.94}); run.status({"stage": "training"}, metrics=m)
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
