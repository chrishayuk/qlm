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
crates/qlm-python   Python bindings: import qlm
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
