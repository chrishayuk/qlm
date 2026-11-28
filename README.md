# qlm: the Q-LM engine

A native engine for Q-LM, a language model learned without backpropagation. It runs the
model's graph computation: a working graph of token occurrences, learned addressing over
it, bounded writes, and read-outs. Python bindings come with it.

Research happens in [`q-lm`](https://github.com/chrishayuk/q-lm), whose Python code is the
reference implementation. The engine reproduces it bit for bit (`make parity`). Design:
[`docs/DESIGN.md`](docs/DESIGN.md) (principles, observability, crates, phases). Parity
contract: [`docs/PARITY.md`](docs/PARITY.md).

## Layout

```
crates/qlm-core     types, budgets, constants
crates/qlm-graph    working graph, addressing, writes, lift counting (+ synthetic data, benches)
crates/qlm-train    HMM contextual roles: forward pass, parallel Baum-Welch
crates/qlm-metrics  mergeable metrics, capability breakdown, watchable run directories
crates/qlm-python   Python bindings: import qlm
python/bin          qlm_watch.py (watch a run from outside), qlm_trace.py (a verified native trace)
traces/             verified golden traces (see traces/README.md)
python/tests        parity with the Python reference
python/bench        engine against reference on real data (JSON results in bench/results/)
```

## Build and test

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
