# qlm: the Q-LM engine

A native engine for Q-LM, a language model learned without backpropagation. It runs the
model's graph computation: a working graph of token occurrences, learned addressing over
it, bounded writes, and read-outs. Python bindings come with it.

Research happens in [`q-lm`](https://github.com/chrishayuk/q-lm), whose Python code is the
reference implementation. The engine reproduces it bit for bit (`make parity`). Design:
[`docs/DESIGN.md`](docs/DESIGN.md).

## Layout

```
crates/qlm-core     types, budgets, constants
crates/qlm-graph    working graph, addressing, writes, lift counting (+ synthetic data, benches)
crates/qlm-train    HMM contextual roles: forward pass, parallel Baum-Welch
crates/qlm-metrics  mergeable metrics, capability breakdown, watchable run directories
crates/qlm-python   Python bindings: import qlm
python/bin          qlm_watch.py: watch a run from outside while it is going
python/tests        parity with the Python reference
python/bench        engine against reference on real data (JSON results in bench/results/)
```

## Build and test

```
python3 -m venv --system-site-packages .venv
make build        # maturin develop --release into .venv
make test         # Rust contract tests
make parity       # bit-identity with q-lm/v4/wgraph.py (RESEARCH=../esoteric/q-lm)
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
```

## Watching a run

A run directory has `events.jsonl` (appended and flushed per event) and `status.json`
(replaced atomically). From any terminal, or any machine that can see the directory:

```
python3 python/bin/qlm_watch.py RUN_DIR          # live view, redraws every 2 s
python3 python/bin/qlm_watch.py RUN_DIR --once   # one snapshot
```

Metrics are kept as sums (`qlm.Metrics`), so shards and workers merge exactly.
