# Proposal: a teaching-grade Python API for the Q-LM engine (for review, not built)

**Status:** proposal (2026-12-05), for review by Chris and the video session. No code changes until it is agreed.

**Goal.** Build language models in Python on top of the Rust engine, with the architecture visible in the code. The
API should be composable, so that each computational step can be written out on screen and checked against the
engine. It should also be general, so that later episodes (contextual representations, transformation, memory)
reuse the same primitives.

## 1. What exists today

**Native module.** `import qlm` (pyo3, maturin, `crates/qlm-python`). It is research-oriented and works on token
ids and numpy arrays.

| need | exists | where |
|---|---|---|
| load a checkpoint | `qlm.BlockModel(path)` (verified: every file's sha256 and the id) | `block.rs` |
| text to token ids | **no** (the CLI has `tokenize`; research scripts copy it) | `qlm-cli/src/block/text.rs` |
| query and key vectors | **no** accessor for `eq1` (the addressing vectors) | |
| relevance parameters | `model.relevance()` → (M, bb), `relevance_qb()` | `block.rs` |
| value table | `model.value_table()` | `block.rs` |
| content and distance terms per candidate | **only in the CLI's `explain`**: the Rust `Model::explain` returns them, but they are not bound | `qlm-block/src/explain.rs` |
| scores, weights, route per position | `model.attention(ids)` → candidates (node, score), route, mass, entropy | `block.rs` |
| the selection/weighting rule | `model.attention_config()` (a dict); the rule itself (`weigh`) is not bound | `attention.rs` |
| states and logits | `model.run(ids)` → routes, states, logits, logp; `model.states(seqs)` | `block.rs` |
| readout matrix | `model.readout()` → W ((D+1) × V1) | `block.rs` |
| prediction with the read removed | **only in the CLI** (`explain`'s "without read") | |
| causal interventions | `model.replay(ids, interventions)` (slot replacement and weights); `--attend` is CLI only | `block.rs`, `explain.rs` |
| incremental generation | `model.session()`, `model.story_session()` (`push`, `next_log_probs`, `sample`) | `state.rs` |
| fit attention | `qlm.Attention(...)`: `read`, `weights`, `states`, `grad`, `loss`, `loss_grad` (the attention kernel, on raw arrays) | `attention.rs` |
| fit readout | `qlm.linear_nll_grad(_l2)`, `linear_grouped_*` (objective and gradient; the optimiser is SciPy, in the research layer) | `readout.rs` |
| download BC/FR | **no** (`qlm pull` is CLI only) | `qlm-cli/src/pull.rs` |
| install without compiling | **no** (no wheels; `pyproject` is 0.1.0, "graph engine") | |

**Conclusion.** The engine already computes every step the video needs. What is missing is a thin layer that:
- handles text;
- exposes the steps one at a time (query/key vectors, the score's terms, the weighting rule, the read, the readout);
- binds the engine's own `explain` and interventions;
- ships as wheels.

None of this needs new model mechanisms.

## 2. Design principles

1. **Two layers, one implementation.**
   - The native module stays the engine's interface. It is renamed `qlm._engine`, and `qlm` re-exports it, so every existing research script keeps working.
   - A small pure-Python package `qlm` (maturin's mixed layout, `python/qlm/`) adds the teaching layer.
   - Every computation the teaching layer does in numpy is a **reference re-statement** of an engine step. A test asserts it equals the engine to 1e-12.
   - Nothing is computed only in Python. The model's answer always comes from Rust.
2. **Steps are functions on arrays, and models hold parameters.**
   - `model.embed`, `model.score`, `qlm.softmax`, `model.read`, `model.readout` take and return numpy arrays.
   - The forward pass can then be written out on screen, and later episodes can swap one step (a contextual value, a second block) without a new class.
3. **Text in, words out.** Every public method accepts text or a list of words. Ids remain available (`model.vocab`), but a beginner never needs them.
4. **No video-specific abstractions.**
   - Names follow the engine's concepts: query, key, value, score (content + distance), weights, read, state, readout, route, intervention.
   - These are the names the README and `explain` already use.

## 3. Proposed interface

```python
import qlm

model = qlm.load("bc")            # a published name (downloaded, sha256- and id-verified, cached) or a path
model.vocab.encode("the dog ran") # -> ids;  model.vocab.decode(ids) -> words;  model.vocab.tokenize(text) -> words

# --- the attention step, one position, written out (each line is numpy; each is checked against the engine) ---
ctx  = model.context("the dog wanted to play with the cat , so the dog ran to the")
#   ctx.words   ['the', 'dog', ..., 'to']        (earlier words: the read's candidates)
#   ctx.current 'the'                            (the word whose next word is predicted)
q    = model.query(ctx.current)                  # addressing vector of the current word   (eq1 row)
K    = model.keys(ctx.words)                     # addressing vectors of the earlier words (rows)
content  = model.content_scores(q, K)            # q M k_j
distance = model.distance_scores(q, ctx.distances)   # bb[band] + q . qb[band]
scores   = content + distance
weights  = model.attention_rule(scores)          # the checkpoint's rule (BC: softmax over every earlier word);
                                                 # qlm.softmax(scores) for the toy
V    = model.values(ctx.words)                   # value rows (the embedding, for BC and FR)
read = weights @ V
state  = model.state(ctx.current, read)          # [e(current); read] (+ role columns for FR, see 3.4)
logits = model.readout(state)                    # state @ W[:-1] + W[-1]
probs  = qlm.softmax(logits)
model.top(probs, 5)                              # [('park', 0.0988), ...]
model.nearest(read, 5)                           # words whose value is closest to the read (cosine)
```

### 3.1 The engine's own account, for checking every line above

```python
a = model.attention(text)                        # binds Rust Model::explain: one row per earlier word
a.words, a.content, a.distance, a.by_query, a.scores, a.weights, a.read, a.entropy_bits, a.effective_reads
model.predict(text, top=5)                       # [(word, p)]
model.predict(text, top=5, read=False)           # read removed (r = 0; FR's attended role reads nothing)
```

`a` matches `qlm block explain` row for row. A test asserts that the written-out pass above equals `a` and
`predict` to 1e-12, for BC and FR.

### 3.2 Causal interventions

```python
model.predict(text, attend="dog")                # route replaced by weight 1 on that earlier word (Model::explain_with_route)
model.predict(text, route={"to": 0.5, "dog": 0.5})
model.predict(text, values={"dog": model.values(["cat"])[0]})   # replace what one word contributes (a value intervention)
```

A word that occurs more than once is refused unless it is given by position (`attend=1`). This avoids ambiguity.

### 3.3 Fitting, with attention and readout independent

```python
data = model.dataset(sentences)                  # text -> the kernel's flat layout (tok, offsets, cur, bands)
att  = qlm.fit.AttentionKernel(model, data)      # wraps qlm.Attention: .loss(p, W), .loss_grad(p, W), .read(p)
p    = model.attention_params()                  # flat [M, bb, qb]; model.with_attention_params(p)
loss, g = att.loss_grad(p, W)                    # one gradient step can be written on screen
W = qlm.fit.readout(states, targets, l2=1e-6)    # the native penalised objective with SciPy L-BFGS
model2 = model.with_readout(W)                   # existing with_readout / with_values / with_relevance
```

`qlm.fit.readout` moves the research layer's established fitting function into the package. It is one
implementation: the research layer then imports it.

### 3.4 Roles, sessions and later episodes

- `model.roles(text)` returns FR's role inputs (the occurrence posterior and the attended role) per position. This binds the existing `role_inputs`.
- `model.state(...)` includes the role columns for FR.
- `model.session()` and `model.story_session()` are unchanged, and accept words: `s.push("dog")`, `s.next(top=5)`.
- Contextual representations, a second block and memory are added later as *values*, *states* and *sessions*.
  The step functions above are the extension points. For example, a contextual value is any array that replaces
  `model.values(...)`, read with the same weights.

## 4. What genuinely needs adding

**Engine bindings, each small and each with a parity test:**
- `explain` and `explain_with_route`.
- `tokenize`, moved from qlm-cli to a library crate (proposed: `qlm-format::text`) so the CLI and Python share it.
- An `eq1` (addressing vectors) accessor.
- `weigh(scores)` for the checkpoint's attention rule.
- Value-replacement interventions (a route-level `explain` with an alternative value row).

**Pull:**
- Move `pull` from qlm-cli into a library module (proposed: `qlm-format::pull`) and bind it as `qlm.pull(name)`, so there is one implementation.
- Cache in `~/.cache/qlm/NAME`.

**Python layer** (about 400 lines over a few files):
- `qlm/__init__.py`: `load`, re-exports.
- `qlm/model.py`: `Model`, `Vocab`, `Context`, the step functions.
- `qlm/fit.py`.
- `qlm/examples/attention_by_hand.py` (the written-out pass on BC) and `qlm/examples/toy_attention.py` (plain numpy, no engine).

**Packaging:**
- Wheels from the release workflow (maturin, abi3 for Python 3.11+, macOS arm64, Linux x86_64, Windows x86_64).
- `pyproject` version follows the workspace (0.2.x).
- Wheels are attached to the GitHub release, so `pip install` works from the release URL. Publishing to PyPI is a separate publish decision for Chris.

**Tests:**
- The written-out pass equals the engine (BC and FR, several prefixes).
- Text round trips.
- Interventions match the CLI's `--attend`.
- The examples run in CI.

## 5. What the ep1 level-2 sequence becomes

| shot | call | checked against |
|---|---|---|
| load BC | `qlm.load("bc")` | id `43e608f2…` |
| content, distance, score and weight per earlier word | `model.attention(text)` and the written-out lines | `qlm block explain` table |
| the read and its closest words | `read`, `model.nearest(read)` | explain's "read is closest to" |
| with and without the read | `model.predict(text)`, `model.predict(text, read=False)` | 9.88% → 0.07% |
| one gradient step | `att.loss_grad(p, W)` on a handful of sentences | `qlm.Attention.loss_grad` |

## 6. Open questions for review

1. **The name of the native module.** Renaming it `qlm._engine` with re-exports keeps scripts working. The alternative is to keep `qlm` native and add `qlm_teach` (two names to learn).
2. **The tokenizer's home.** It could live in `qlm-format::text` (shared data handling), or in a small new module in `qlm-block`.
3. **The pull cache location** (`~/.cache/qlm`), and whether `qlm.load("fr")` may download without an explicit `qlm.pull`. Proposed: yes, with a printed line naming the URL and the verified id.
4. **PyPI.** `pip install qlm` needs a PyPI release, and the name `qlm` may be taken. Until then, the install is from the GitHub release wheels.
