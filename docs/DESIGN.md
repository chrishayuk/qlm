# Q-LM engine: design

> **The architecture specification is [`architecture/`](architecture/README.md)**, with its principles in
> [`architecture/principles.md`](architecture/principles.md). This document records the engine's design decisions
> and history. Where they differ, `architecture/` describes the target and `architecture/status.md` what is built.

For current graph infrastructure, see the [Knotrail integration](architecture/knotrail.md).
QLM delegates ordered path expansion to an embedded Rust library. The historical
stocktake below predates this change.

The engine runs Q-LM's learned computation natively. The research layer stays in Python
(`chrishayuk/q-lm`) and decides *what* to compute. The engine implements the operations
whose semantics have stabilised, and it must reproduce the Python reference exactly.

## Status of this document (2026-12-08 stocktake)

This document mixes three things, now kept apart. Details are in `docs/stocktake/`.
- **Architecture at the stocktake** (`stocktake/02`). Three engines shared no state:
  - the working graph (`qlm-wgraph`), then used by no shipped model;
  - the language model (`qlm-block`), with its own private stores and a fixed pipeline;
  - the computation crates (`qlm-alu` → `qlm-synth`).

  Since then the convergence has connected them: a composed session's document state is one working graph (Token,
  Sentence, Entity and Capability nodes, the numeric read's regions), the capability library is a checkpoint section,
  and the bounded cycle (`qlm_block::cycle`) runs capabilities, effects, dense maps and the composed session's
  distribution steps over the graph (13 December 2026: every composed mechanism is a step of one ordered list). What
  remains transitional is in `architecture/status.md`.
- **Transitional mechanisms.** These are kept until migrated, with parity:
  - the base story session's per-session arrays, and the token array read path;
  - the numeric read's own derivation enumeration, beam and scoring;
  - the Python wrapper layers of research candidates.
- **Target architecture** (`stocktake/03`, under review). Graph-native QLM:
  - an immutable, content-addressed model graph;
  - a mutable, typed working graph of tokens, entities, quantities, collections, events, results and capabilities,
    with shared `NodeId` identity;
  - one cycle, address → read → transform → write → re-address, with common contracts and several implementations
    of each.

Sections below that describe intent rather than code are marked. The principle "No layer sequence is hard-coded"
holds for `qlm-wgraph` only: `qlm-block` runs a fixed order (`model/execute.rs`).

## Principles

- **Port the machinery, not the architecture.** The engine provides operations
  (address, read, write, decode, count). The learned model says which operations run,
  in what order, with which tables. No layer sequence is hard-coded (true of `qlm-wgraph`; not yet of
  `qlm-block`, see the status above).
- **Limit computation, not context.** Stored context has no architectural limit. The caller supplies every budget.
- **Two graphs with different lifecycles.**
  - The *model* (a checkpoint) is immutable and shared
    across stories and threads.
  - The *working graph* (`Graph`) is per story and mutable.
- **Compatible at the boundaries, independent at the core.** Python bindings, a portable
  model format and, later, Hugging Face distribution. No PyTorch dependency, and no
  tensors where a sparse graph is the natural form.
- **Measured, not asserted.** Benchmarks record the machine's load average beside every
  result.

## Crates

| crate | responsibility | status |
|---|---|---|
| `qlm-wgraph` | working graph: Token occurrences and typed state (`graph`, `state`), the `Address` contract (`address`), dense rows and their addressing (`dense`, `dense_address`, `linalg`), scoped regions (`region`); the signed log-linear decoder (`decoder`). Being dissolved: `architecture/remediation-0101.md` | implemented |
| `qlm-metrics` | observability: mergeable metrics, the standard capability breakdown, role statistics, operation counters, watchable run directories | implemented (basic and detailed levels) |
| `qlm-format` | immutable model checkpoints: hashed manifest, vocabulary, `.npy` arrays, verified on open | implemented (FBLOCK checkpoints) |
| `qlm-block` | the embedding-native block: one module per stage (represent, address, route, read, transform, decode; the readout's forward pass with its objective and gradient in `readout::linear`), traced execution, dependency-aware counterfactual replay; the HMM of contextual roles (`hmm`: one forward filter for the role block and the forward pass, role posteriors, full distributions; parity-tested to 1e-12); learning in `fit`: the base model and the acquired reads, as `qlm fit` and `qlm acquire` run them. The fits of the attention step, value tables, the interaction block, the story read and the HMM left the engine on 26 December 2026 | implemented, parity-tested |
| `qlm-python` | Python bindings (`import qlm`), one module per bound area: `Graph`, `Hmm`, `Decoder`, `Metrics`, `Run`, `file_sha256`, `BlockModel`, `linear_nll_grad`, `linear_nll`, `linear_nll_grad_input` (the readout's credit to its input columns, for the attention step), `linear_nll_grad_l2` (the L2-penalised readout objective, separate weight and bias strengths), `linear_grouped_nll_grad_l2` (the same objective over grouped interchangeable classes, e.g. all classes unseen in training, with optional sqrt(multiplicity) rescaling; exact), `checkpoint_manifest` | implemented |
| `qlm-alu`, `qlm-store`, `qlm-step` | exact values (including `Value::Ref(NodeId)`), bounded memory, bounded steps and rules | implemented, parity-tested |
| `qlm-program` | program graphs, exact execution (with traced calls, `exec::call_traced`), promotion to operations, content-addressed capability library and its JSON store form (`capability`, `capability::json`), execution modes, effects (`effect`), derivation templates (`template`) | implemented |
| `qlm-synth` | acquisition: exact graph search, term stage, staged search on one budget, static selection, behaviour rows, call memory; effect acquisition (`effect`); promotion of cycle templates (`compose::from_template`) | implemented |
| `qlm-block` (further) | story layer, exact memory and mixtures, slots, span copy, spell, quantity, counted gate, compare, compose, sections, interaction, correction | implemented; **transitional** (private state, see status) |
| `qlm-block` (graph-native) | token nodes and the block's attention as an `Address` (`token_graph`), capability invocation (`invoke`), effects on the graph (`effects`), the bounded cycle (`cycle`), the model's capability library (`model_library`), capability addressing (`capability_address`) | implemented (see `architecture/status.md`) |
| `qlm-cli` | command line (`run`, `serve`, `fit`, `acquire`, `block ...`, `story`, `pull`) | implemented |
| `qlm-grammar` | QLM-001..005 grammar experiments | removed 2026-12-08 (closed experiments); preserved at the tag `archive/qlm-grammar-2026-12-08` |
| `qlm-format` (further) | capabilities as sections | implemented (`capabilities/1`, `capability-address/1`, `docs/SECTIONS.md`) |
| `qlm-ir`, `qlm-distributed`, `qlm-server` | declarative operations, sharded counting, inference API | later |

## Observability

Every run should explain itself, and be watchable from outside while it is going.

**Rules.**
- **Sufficient statistics only.** Metrics are counts and sums (tokens, summed bits, a
  reference's summed bits, posterior mass, entropy sums, operation calls, time and items).
  Averages are computed when reported. So workers, shards and runs merge exactly by
  addition (`Metrics::merge`).
- **Measurement is separate from computation.** Recording never changes what the engine
  computes.
- **Activity is not contribution.** An operation that fires often is not thereby useful.
  Causal contribution needs controlled ablations.
- **Levels:**
  - `Off`: nothing recorded;
  - `Basic`: loss and throughput;
  - `Detailed`: the capability breakdown and operation counters.

**Watching from outside:** `python/bin/qlm_watch.py RUN_DIR [--interval S] [--once]`. It shows state, heartbeat age (flagging STALE), resources, recent events and status. It uses
the standard library only, so it can watch over a mount or on a copied directory.

**Not yet built:**
- traces of the other operations (the HMM, decoders, transformations);
- checkpoints and resume;
- a registry of runs, with lineage (which run produced which artefact);
- remote aggregation of many machines' run directories into one view;
- the native `qlm compare` command.

The protocol comes first; dashboards of any kind read the same files.

## Phases

1. **Native graph kernel.** Done.
2. **Numerical parity.** Done for the block and the HMM (`PARITY.md`).
3. **Native training.** Parallel counting with deterministic reductions, and reusable
   training artefacts.
   - Not done: the decoders (WG-002/003, and BLOCK-001's signed decoder), and the n-gram
     and class models.
4. **Standalone inference.** Load a saved model and generate without Python or the
   training corpus.
5. **Distributed execution.** Sharded counting across machines. Additive counts merge
   exactly. Smoothing, pruning, class induction and EM do not, and need coordinated
   phases.

## The signed decoder (`qlm_wgraph::decoder`)

P(y) ∝ exp(Σ_j θ_{j,b} f_j(y)), with signed weights per feature and position bucket. It is
generic: it does not know where its evidence features come from (n-grams, class models,
graph reads, roles).

**Structured features, exact and memory-bounded.** A feature at a position is a background,
`cst + base[y] + table[map[y]]`, plus sparse overrides, or (the fallback) dense:
- `base`: a shared registered vector;
- `map` and `table`: a registered token map, such as each token's class, and a per-position
  table, such as a class model's log class probabilities.

Rows are materialised a position at a time, in parallel, and discarded.
- On 508 TinyStories positions with 25 features: 73.5 MB of descriptors against 866 MB dense.
- The 5-gram and the HMM, with no exposed structure, are dense.

**Fitting.** Damped Newton per bucket with the reference's rule (step from H − 1e-6 I,
backtracking, stop below 1e-7 per position), plus optional L2 and a gradient-norm criterion.
Sufficient statistics are summed over fixed chunks and merged in chunk order, so they are
deterministic.

**Parity** (`q-lm/v5/test_decode_parity.py`), against the dense float64 computation on real
positions:

| check | worst difference |
|---|---:|
| next-token distribution, relative | 8.5e-14 |
| log-likelihood, relative | 1.3e-15 |
| gradient, relative | 1.2e-15 |
| Hessian, relative | 3.0e-14 |
| fitted weights, absolute (same iteration count) | 2.6e-13 |

**Not yet:**
- the fully structured normalisation (D3: per-step sums over shared bases and class tuples,
  so that a position costs only its explicit entries);
- L-BFGS for many features;
- checkpointing;
- live metrics from inside the fit (the iteration log is returned per bucket).

The exact sums, the gradient and the Hessian are additive across workers, so distributed
fitting needs only their reduction.

## Not yet in the engine

See [`architecture/status.md`](architecture/status.md) for the current list. From the original design:
- The contextual conjunction decoder (WG-003). It is still a research result, so it
  stays configurable in Python until it is confirmed.
- Factorised addressing: a Python prototype first.
- Learning rules for routes and embeddings (T2, T3-lite): research hypotheses, kept in
  Python. The engine provides their primitives (`slot_sweep`, `replay`, the matched-slot
  policy).
- The n-gram (already in Rust in the research repo, `qlm knprobs`), the class models and
  the mixture.

## The embedding-native block (`qlm-block`)

The FBLOCK architecture (research: `q-lm/v6/fblock.py`), run natively from a checkpoint. The
code is laid out as the architecture: each stage is a module with its own type, and
`Model` is their composition.

| stage | module | computes |
|---|---|---|
| represent | `embed` | `Embeddings`, dense or sparse (CSR); identical results |
| address | `address` | s(t, j) = (q_cur M) . k_j + bb[band] + q_cur . qb[band] (qb optional, ATTENTION-LEARN-003); `Relevance` is swappable |
| route | `route` | read slots (node, weight) from a `Policy`: `Threshold` (as fitted), `Matched` (the fitted slot count and weights, filled by another relevance), `Explicit` |
| read | `read` | r = Σ weight · e(node), in slot order |
| transform | `memory` | the key-value memory on [e_cur; r]: nearest keys, softmax weights, weighted values |
| role (optional) | `role` | role blocks, in order, each g = (u P - mu) · scl appended to the state x = [e; r; f; g_1; ...]: u the current word's HMM forward posterior given the prefix (`occurrence`; filter restarted at each sentence, one step per token, so sessions and full runs agree), its row of an average-role table (`static`), or an average-role table read through the position's route, u = Σ_slot weight · T[token at slot], the route the read uses (`attended`; T's START row must be zero). Checkpoint, one of: legacy `config.role` {kind, dim, states} (one occurrence or static block) with arrays `role_pi`, `role_a`, `role_e` (K x V1), `role_p` (K x dim), `role_mu`, `role_scl` (1), `role_table` ((V + 2) x K, static only); or `config.roles`, a list of {kind, dim, states, prefix} with arrays `<prefix>_p`, `_mu`, `_scl`, plus `_pi`, `_a`, `_e` (occurrence) or `_table` (static, attended); inconsistent sections are refused (`model/load.rs`); absent means no role block (research: `q-lm/v6/ctx10k.py`, `v6/derive_ctx.py`, `v6/derive_ctx100k_k4.py`) |
| decode | `readout` | the linear-softmax readout, including a delta form (z + Δx W) for changed states |
| provenance | `provenance` | `Provenance`, `Intervention`, `Counterfactual`, `Stage`, `Eval` |
| inspection | `explain` | `Explanation`: one prediction's scores by term (content, distance, by-query), weights, read, logit parts, and the read-ablated prediction recomputed from the state |

Attention routing and memory lookup share one selection rule (`address::top_k`: descending,
ties by index).

**Traced execution.** `Model::run` records every stage at every position: the routes, reads,
memory activations, transform outputs, states and logits.

**Dependency-aware replay.** A position's stages run in order (address, route, read,
transform, decode). An intervention invalidates a stage and everything after it at the
positions it touches, and `Model::replay` recomputes only those, counting what it
recomputed:

| intervention | recomputed |
|---|---|
| a read slot's node or weight, or a route (position t) | read, transform, decode at t |
| a memory value | transform, decode where that key was active |
| a memory key | transform, decode everywhere |
| a decoder column | decode everywhere |

When the readout is unchanged, decoding is a delta on the recorded logits: only the readout
rows of the changed blocks (r, f) are multiplied, batched over candidates. Input embeddings
are not yet an intervention: they reach addressing, routes and reads at every later
position that sees the token.

**What stays in Python.** Credit estimators (T2's centred same-slot values), refits, the
embedding-intervention policies and every other learning rule. The engine supplies their raw
material: `slot_sweep` (every slot × every alternative occupant) and `replay`.

## Checkpoints (`qlm-format`)

An FBLOCK checkpoint is a directory, written once:
- `manifest.json`: the format and version, the configuration (arm, sizes, bands, budgets,
  the embedding file's hash), the data identifiers (training-sentence count; sha256 of the
  train, dev and vocabulary files), provenance (producer, arguments, the producer's hash, the
  research commit and whether it was dirty), and a sha256 per file;
- `vocab.txt`;
- `arrays/*.npy`: float64, C order (version 2 adds integer arrays, `docs/SECTIONS.md`).

**The checkpoint id** is the sha256 of the manifest's canonical JSON (keys sorted, no
whitespace, ASCII escapes; Python's `json.dumps(sort_keys=True, separators=(",", ":"))`),
excluding `checkpoint_id` and `created`. Floats are not allowed in the hashed content
(their text form is not portable), so continuous values live only in arrays.

**Immutability.**
- The writers (Rust `qlm_format::write`, Python `q-lm/v6/ckpt.py`) refuse an existing
  directory, write through a temporary directory and a rename, and mark files read-only.
- `Checkpoint::open` verifies the format, every file's hash and the id.

Experiments load one checkpoint instead of refitting the base in every arm, so arms differ
only in their learning mechanisms (`q-lm/v6/fblock_ckpt.py` writes one).

**Sections and format version 2.** The ported research mechanisms (exact memory, mixture, slots,
span copy, spell, the numeric read and its policy), the composition, the capability library and a
fitted capability address are optional, versioned checkpoint sections; those with integer arrays
make the checkpoint format version 2. The model sections (readout refit, story read, interaction,
story parameters) are float64 only. A checkpoint without sections is version 1 and unchanged. See
`docs/SECTIONS.md`.

## The linear-softmax readout (`qlm_block::readout::linear`)

The mean negative log-likelihood of softmax(x W[..D] + W[D]) and its gradient for the whole
weight matrix: the expensive part of the readout fit. The optimiser stays in the research
layer (SciPy's L-BFGS calls it).
- Rows are split into a fixed number of groups (64), independent of the thread count. Each
  group is summed in row order, and groups merge in group order, so results are
  deterministic.
- Matrix products use `matrixmultiply` (pure Rust), one call per 256-row chunk inside a group.
- One row on aarch64 (a generation step) walks the weights in place (`row.rs`), because the library first copies the whole weight
  matrix. Same bits as the library, checked by a test over 156 sizes; the library version is locked.

## Block benchmarks

Measured on Apple silicon with 16 cores, while ten research experiments were running (load
average 11.5-15.6), so the absolute times are pessimistic.

**Synthetic weights at the 10k model's sizes** (`make bench`,
`bench/results/criterion-block-20261129.txt`):
- replaying one read slot costs 0.30 ms (F1) and 0.60 ms (F3), against 2.0 and 5.0 ms for the
  full re-run it replaces;
- one slot's alternatives cost 1.0 ms (F1) and 3.2 ms (F3). They were 10.4 and 18.2 ms before
  candidates were batched into one delta product.

**Real data against the reference** (`make bench-block`, `bench/results/block-F3-*.json`, F3 at
10k):

| operation | reference | engine | speed-up |
|---|---:|---:|---:|
| evaluate dev 3000-4999 (2,000 sentences) | 4.06 s | 0.59 s | 6.8× |
| T2's same-slot measurement (500 fit sentences, about 100k comparisons) | 13.5 s | 2.49 s | 5.4× |
| readout objective and gradient (140,582 positions × 96 → 8,526) | 8.80 s | 2.67 s | 3.3× |

The readout objective is the base fit's inner loop: about 130 evaluations per L-BFGS fit.

## Execution modes, incremental sessions and long context (`qlm-block`)

**Modes** (`Model::execute(seq, policy, Mode)`). Every mode runs the same per-position code
path, `Model::position`, so predictions are identical, bit for bit, in all three. That is
checked in `tests/execution.rs`.

| mode | records | for |
|---|---|---|
| `Fast` | predictions only | scoring, evaluation |
| `Inspect` | routes, reads, memory activations and states, without the logits | inspection, route statistics (`evaluate`) |
| `Full` | everything, including per-position logits | interventions (`Model::intervene`, Python `replay`), slot sweeps |

`intervene` and `slot_alternatives` refuse a provenance without logits (not `Full` mode). Logits are decoded in
fixed 64-row chunks; a row's result does not depend on the chunking.

**Incremental sessions** (`Session`).
- Appending a token computes only the new position: its addressing, read, transform and decode.
- A position's state depends only on the tokens before it, because reads take earlier nodes'
  input embeddings, not their states. So the tokens are the whole cache, and the per-prefix
  logits are kept so sampling and appending compute them once.
- A session reproduces full-prefix execution bit for bit: next-token distributions, token
  log-probabilities and routes, on sentences up to 300 tokens, for F1 and F3 under v1 and v2
  memory, with threshold and matched policies.
- Explicit routes are whole-sentence and are refused.

**Long context.** Stored context, search cost and the active budget are separate quantities.
Synthetic F3 at the 10k model's sizes, v2 memory, one incremental step (`cargo bench -p
qlm-block`, "session step against stored context"), measured under load average about 20
during an experiment:

| stored nodes | whole step | addressing alone (search) |
|---:|---:|---:|
| 128 | 2.1 ms | 4 µs |
| 1,024 | 2.3 ms | 31 µs |
| 10,240 | 3.0 ms | 0.33 ms |
| 102,400 | 6.4 ms | 3.9 ms |

- Stored context costs 8 bytes per token (the token ids).
- The read budget (4 slots) and the memory budget (4 keys) are fixed.
- The search cost is linear, about 37 ns per stored node. It overtakes the fixed cost (read,
  transform, decode: about 2 ms, mostly the 8,526-class decode) near 50,000 nodes.
- Bounding the search needs an index; exact and approximate backends are a later step, measured
  by recall and prediction difference.

**Selection.** `address::top_k` selects the top k partially, then sorts only those, whenever k
is small against the candidates: a memory lookup of 4 keys from about 1,000. The order (descending
score, ties by index) is total, so the result equals the full sort exactly. That is checked
against `top_k_full_sort` on random, heavily tied and filtered inputs.

**Parity of these changes with the published engine:** bit-identical on qualified checkpoints
(F1, F2 v2 and F3 v2 at 10k, 300 select sentences): log-probabilities, routes, memory keys,
evaluation sums and slot sweeps.

**Composition, a design for later (not implemented).** *Partly superseded:* further heads exist (`heads`,
checkpoint feature `heads/1`, with contextual values `context-value/1`); blocks of heads do not. The interfaces still
assume one addressing operation and one transformation. Multiple heads and blocks need:
- a `Head` as (addressing vectors, relevance, routing rule, budget);
- a block as a list of heads, a read combiner (concatenation or a sum, its own block of the
  state) and a transformation;
- a checkpoint section per head and block, versioned like the memory.

The per-position path (`position`) is the seam:
- heads become a loop over route-and-read;
- blocks become a fold, where block b's input is block b − 1's state at the same position.

At that point a session's cache must hold earlier positions' block states, because block b's
addressing may read block b − 1's states. Dependency-aware invalidation then matters for
incremental execution too.

None of this is built until an experiment asks for heads or depth.

## Representations as first-class, replaceable tables (a design; not implemented)

*Partly superseded:* a value table separate from the embedding exists (`Model::with_values`, checkpoint feature
`values/1`), as do the further heads' own value tables; the general named-table binding below does not.

**The motivation:**
- the block reads the same static embedding for addressing, reading and transforming;
- a transformer projects each token into separate query, key and value spaces;
- the research question is whether learned, operation-specific representations (above all, value
  representations: what a read returns) improve the block, without changing addressing or
  routing.

The engine should make each representation independently replaceable, measurable and
intervenable. It does not choose how they are learned.

**A node carries named representations,** each looked up by token and later by contextual state:

| representation | used by | today |
|---|---|---|
| `base` | the current node's own block of the state | `ein` |
| `query` | addressing, the current node's side | `eq1` (the first 16 dimensions of `ein`, renormalised, then 1) |
| `key` | addressing, the candidate's side | `eq1` |
| `value` | read: what a routed node contributes | `ein` |
| (computed) memory input | the memory's input u | [base; read]: computed, not a table (below) |

**Kinds of representation.** Only some of them are tables, and the engine must not conflate them:

| kind | example | where it lives |
|---|---|---|
| static | the token embedding | a checkpoint table, indexed by token |
| learned, operation-specific | query, key or value tables | checkpoint tables, indexed by token |
| computed | a read result, the memory's input and output | produced per position, recorded in the trace |
| contextual | the representation of one token occurrence | produced per position; an operation reading it depends on that position's computation |
| persistent | a state kept for later computation (depth) | the session's cache, with dependency-aware invalidation |

Only static and operation-specific tables are swapped by the table contract below. Computed and
contextual representations are intervened on through the trace, as reads and memory are today.

**The contract:**
1. **A representation table** is an immutable, hashed array in the checkpoint, (V + 2) × d_rep. The
   manifest names which table each operation uses, so today's single `ein` is just every name
   bound to the same table.
2. **Versioned binding.** A checkpoint without bindings is today's model, bit for bit, as memory
   v1 and v2 are versioned now.
3. **Shapes are per operation.** The value width can differ from the base width; the readout's
   read block then has the value width.
4. **Interventions:** replace one token's row in one table (`RepresentationRow { table, token,
   row }`). Replay recomputes:
   - a query or key row: addressing and routes at the positions that see the token, then
     everything after them;
   - a value row: read onward, where the token is read;
   - a base row: the state onward, where the token is current.
5. **Attribution:** per table, the change in loss when the table is replaced by a control
   (shuffled rows, or the base table). It is measured with Fast-mode evaluation, and it
   measures predictive contribution without retraining.
6. **Independent replacement:** a checkpoint can be derived by replacing only the value table,
   with addressing, routes and memory fixed. That lets an experiment isolate READ from FIND,
   without reopening routing credit.

**What is not decided here:** how value or query and key representations are learned
(predictive factorisation, alternating optimisation against the readout, contextual
representations). Those are research arms, in Python first.

**Storage note:** today a session stores only token ids (8 bytes per token), because reads take
static input embeddings. Contextual representations, a node's computed state read by a later
operation, would make the session hold per-node vectors, as a transformer's KV cache does. The
session's cache and invalidation design (above) is where that cost would be accounted for.

## Attention configuration (`attention.rs`)

A position's read is four independent stages:

| stage | options | default (the fitted model) |
|---|---|---|
| **address** | the fitted bilinear relevance s = (q M) · k + band bias | — |
| **candidates** | earlier words; plus the current node (self, distance 0) and START (distance t, from position 1); optional window | earlier words |
| **select** | all; positive; top k; positive top k | positive top `top` |
| **weight** | damped s/(Σs + 1); unit-sum s/Σs; softmax exp(s/temp)/Z; uniform 1/n | damped |

**Why they are separate.** They were one rule. Separating them is how QLM-ATTENTION-GAP-001 found,
at 10k with matched readout refits:
- the damping cost 0.083 bits;
- dense softmax over every candidate gains 0.120;
- uniform weighting over every earlier word matches the best softmax.

**Checkpoint form.** `config.attention` holds
`{"selection", "k", "weighting", "temp", "self", "start", "window"}`. The temperature is a
string, because checkpoint ids hash canonical JSON with no floats. It is validated on load: for
example, damped and unit-sum weighting need positive selection.
- A checkpoint without the section keeps the fitted rule (`AttentionConfig::legacy(top)`), bit
  for bit. A test checks this against `threshold_route`.
- `v6/ckpt.py derive` writes a derived checkpoint with an attention section and its matched
  readout. `ckpt/fblock-F1-10k-att-soft2t` reloads to reproduce its recorded scores to 6.9e-13.

**Inspection.** `Model::attention_at(seq, t)` (Python: `BlockModel.attention(seq)`) returns:
- every candidate's node and raw score;
- the route;
- the read mass;
- the entropy of the weights, and the effective reads (2^entropy).

It runs the same code as the route.

**Parity.** The batch, Fast, Inspect, Full and incremental-session paths agree bit for bit under
every tested configuration: legacy, unit-sum, dense softmax, uniform, self + START, and a window
with top k.

**Python** adds `with_attention(dict)` and `attention_config()`. `with_reads(...)` remains as a
shorthand onto the configuration, for the existing experiment scripts.
