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
- **Observability:** mergeable metrics, a standard capability breakdown, run directories
  that can be watched from outside while a run is going, and verified per-pass computation
  traces.

The research behind it lives in [`q-lm`](https://github.com/chrishayuk/q-lm). Its Python
code is the engine's reference implementation: the working graph is bit-identical to it,
and the HMM matches it to 1e-12 ([`docs/PARITY.md`](docs/PARITY.md)).
- **Note:** the reference revisions cited in the parity contract and the traces are recent
  `q-lm` commits that are **not yet published**.
- Until they are, the parity tests and the trace reproduction cannot be run from public
  code.
- The engine itself, its contract tests and benchmarks, and the recorded traces need nothing
  unpublished.

Design: [`docs/DESIGN.md`](docs/DESIGN.md) (principles, observability, crates, phases).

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

## Layout

```
crates/qlm-core     types, budgets, constants
crates/qlm-graph    working graph, addressing, writes, lift counting (+ synthetic data, benches)
crates/qlm-train    HMM contextual roles: forward pass, parallel Baum-Welch
crates/qlm-metrics  mergeable metrics, capability breakdown, watchable run directories
crates/qlm-python   Python bindings: import qlm
crates/qlm-cli      the qlm command: trace a sentence, look up a lift (WG-001 model built in)
python/bin          qlm_watch.py (watch a run from outside), qlm_trace.py (a verified native trace)
traces/             verified golden traces (see traces/README.md)
python/tests        parity with the Python reference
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
make parity       # graph: bit-identity with q-lm/v4/wgraph.py; HMM: to 1e-12 with v5/hmm.py
make watch RUN=d  # watch a run directory from outside
make bench        # criterion microbenchmarks on synthetic stories
make bench-py     # engine against the reference on TinyStories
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
