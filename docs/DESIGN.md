# Q-LM engine: design

The engine runs Q-LM's learned computation natively. The research layer stays in Python
(`chrishayuk/q-lm`) and decides *what* to compute. The engine implements the operations
whose semantics have stabilised, and it must reproduce the Python reference exactly.

## Principles

- **Port the machinery, not the architecture.** The engine provides operations
  (address, read, write, decode, count). The learned model says which operations run,
  in what order, with which tables. No layer sequence is hard-coded.
- **The Python reference is the specification.** Every ported operation has a parity
  test against `q-lm/v4/wgraph.py`. "Same" means bit-identical: the same keys in the same
  order, and the same floating-point values. Where the engine is deliberately not
  bit-identical (parallel reductions), it says so and is checked to a stated tolerance.
- **Limit computation, not context.** Stored context has no architectural limit.
  - **Result budgets** (`Budgets`): at most 64 addressed nodes per operation, 16 written
    features per node per type, and a prune threshold. These bound what an operation
    *produces*.
  - **They do not bound the work of finding those nodes.** Addressing visits every earlier
    node holding a key value in the query's lift row, which is linear in the matching
    prefix and quadratic over a story. Lift counting through written features scans every
    earlier node at each position.
  - A true computational budget (a cap on index lookups per operation, or an aggregated
    index) is still to be designed. Until then, measured work (`Graph::lookups`) is
    reported beside results.
  - The 4,096-node addressing window is a benchmarking constraint only.
- **Pay only for what the program uses.** Writes onto earlier nodes (revision) are an
  option per program (`frozen`). They cost about 11 times as much as a frozen two-pass
  graph (`make bench`), and no predictive benefit has been measured for them yet
  (WORKING-GRAPH-001).
- **Two graphs with different lifecycles.**
  - The *model* (`Program`: operations, lift tables, classes) is immutable and shared
    across stories and threads.
  - The *working graph* (`Graph`) is per story and mutable.
- **Compatible at the boundaries, independent at the core.** Python bindings, a portable
  model format and, later, Hugging Face distribution. No PyTorch dependency, and no
  tensors where a sparse graph is the natural form.
- **Measured, not asserted.** Benchmarks record the machine's load average beside every
  result.

## Exactness rules (learned from the first parity run)

- **Insertion order everywhere.** Python dicts preserve insertion order, and the
  reference's floating-point sums follow it. The engine uses `IndexMap` for every map
  whose order reaches a sum or a tie.
- **Python's `sum()` is not left-to-right addition.** CPython 3.12+ sums floats with
  Neumaier compensation. Each place the reference calls `sum()` uses `py_sum`. Each
  place it uses `+=` uses plain addition.
- **Ties at the `max_addr` cut are broken by node index.** The reference's default
  orders ties by CPython set iteration, which nothing else can reproduce. Its
  `TIE = "node"` mode is the specification.
- **Stable sorts where the reference sorts.** Python's `sorted` is stable, and so is
  `slice::sort_by`.

## What a saved model must record

So that a model trained on one machine, or merged from several, runs identically on
another:
- the operation semantics version (the reference revision it matches);
- the tie rule at budget cuts (node index);
- the summation rule (Python-compatible compensated sums, or plain);
- numerical precision (f64 throughout so far);
- the budgets;
- whether each table came from exact sequential counting or a parallel reduction, which is
  deterministic but grouped by story.

## Crates

| crate | responsibility | status |
|---|---|---|
| `qlm-core` | feature values, token and node ids, budgets, smoothing constants | implemented |
| `qlm-graph` | working graph: typed sparse features, inverted index, addressing, bounded writes, read-outs, lift counting, parallel scoring | implemented, parity-tested |
| `qlm-train` | statistical learning: the HMM of contextual roles (forward pass, role posteriors, full distributions, parallel Baum-Welch with bounded-memory deterministic reduction) | implemented, parity-tested (1e-12) |
| `qlm-metrics` | observability: mergeable metrics, the standard capability breakdown, role statistics, operation counters, watchable run directories | implemented (basic and detailed levels) |
| `qlm-decode` | signed log-linear decoding over structured evidence features; parallel Newton fitting | implemented, parity-tested |
| `qlm-python` | Python bindings (`import qlm`): `Graph`, `Program`, `LiftTable`, `count_lift`, `Hmm`, `Decoder`, `Metrics`, `Run`, `file_sha256` | implemented |
| `qlm-format` | portable model serialisation (vocabulary, tables, programs, provenance) | next |
| `qlm-runtime` | inference sessions, scheduling, budgets, sampling | next |
| `qlm-ir` | a declarative representation of a model's operations (QLIR) | designed later, when the operation set settles |
| `qlm-train` (further) | decoders (signed log-linear, maximum entropy), n-gram and class models, structure selection | next, after Python validation |
| `qlm-distributed` | sharded counting with deterministic reduction; model shards | later |
| `qlm-hub` | Hugging Face Hub distribution | with `qlm-format` |
| `qlm-server`, `qlm-cli` | inference API, command line | later |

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
  - `Detailed`: the capability breakdown and operation counters;
  - `Trace`: per-pass computation traces of the working graph (`Graph.tracing`,
    `take_trace()`). Each pass records:
    - the query node and its q-features;
    - the addressed nodes with their scores (in kept order);
    - the total and the write strength;
    - what was read (node, value, weight);
    - the written feature after its bounds;
    - the nodes revised by the backward write.

    First milestone; see `traces/README.md`.

**The standard capability breakdown** (`Metrics::add_token`). Bits per token, optionally
against a reference model's bits on the same tokens, by:
- position in sentence: 0, 1, 2, 3, 4, 5–9, 10+;
- target frequency band: the 50 most frequent words, ranks 51–500, rarer, unseen, END;
- whether the target occurred earlier in the context.

Each group reports its tokens, share, mean bits, the reference's mean bits, the gap, and its
share of the total gap.

**Role statistics** (`RoleStats`): summed posterior mass per state, which gives state
utilisation, and the summed posterior entropy.

**The run directory** (`RunDir`, Python `qlm.Run`; the research repo writes the same format
with `v2/runlog.py`):
- `events.jsonl` holds one JSON object per line:
  - `t` (Unix seconds), `elapsed` (seconds since start) and `kind` (`start`, `end`, or
    any stage name);
  - the event's fields.

  Each record is flushed as it is written. A reader keeps only complete lines.
- `status.json` holds the latest snapshot (stage, progress, estimated time left, results;
  optionally `metrics` and a text `report`). It is written to a temporary file and renamed,
  so a reader never sees a partial file.
- The `start` event records what makes a run reproducible: script, arguments, data
  directory and size, and where available corpus hashes (`file_sha256`), commits and
  hardware.

**Run contracts** (both writers implement them; tested in `qlm-metrics` and with the Python
`runlog`):
- **A unique run id** on every event and status.
- **One writer per run directory:** `writer.lock` holds the run id, pid and host. A second
  writer is refused.
  - The Python writer replaces a lock only if its owner is on the same host and its pid is
    dead. A lock from another host is never removed automatically.
  - The engine always refuses, and asks for the lock to be removed by hand.
- **Status writes are serialised:** foreground updates, the heartbeat thread and `finish`
  share one lock, and each thread writes its own temporary file before the rename.
- **Lifecycle:** `state` is `running`, then `completed`, `failed` or `cancelled`, recorded
  in status.json and in a final `end` event.
  - `completed` comes only from an explicit `finish`.
  - The Python writer marks an uncaught exception `failed`, an interrupt `cancelled`, and
    any exit without `finish` `failed` ("exited without finish").
  - The engine marks a run dropped without `finish` as `failed`.
- **Heartbeat:** `heartbeat` (Unix seconds) and `heartbeat_every` in status.json. The Python
  writer refreshes them from a background thread every 10 seconds, with resources (maximum
  RSS, CPU seconds). The engine's caller calls `heartbeat()`.
- **Cancellation from outside:** create `RUN_DIR/cancel`. The run sees `cancelled()` and
  stops at its next check, so processes are not killed blind. Only a cancel file newer than
  the run's start counts: one left by an earlier run is ignored, and recorded.
- **Reference coverage:** a gap is computed only over the tokens that have a reference
  (`n_ref`, `bits_on_ref`). The report says when a reference covers part of a group.
- **Role identity:** role statistics carry their model snapshot and state count, and
  refuse to merge with another model's. A refused merge changes nothing (checked before any
  field is added).
- **Floating-point merging:** counts merge exactly. Sums of floats are deterministic only
  for a fixed merge order, so merge shards in a fixed order (by shard id) for reproducible
  totals.
- **Levels are declared, not yet wired:** `Level` exists, but the engine's operations do not
  yet consult it. Their instrumentation and overhead controls are still to be wired through.

**Watching from outside:** `python/bin/qlm_watch.py RUN_DIR [--interval S] [--once]`. It shows state, heartbeat age (flagging STALE), resources, recent events and status. It uses
the standard library only, so it can watch over a mount or on a copied directory.

**Not yet built:**
- traces of the other operations (the HMM, decoders, transformations);
- checkpoints and resume;
- a registry of runs, with lineage (which run produced which artefact);
- remote aggregation of many machines' run directories into one view;
- the native `qlm compare` and `qlm trace` commands.

The protocol comes first; dashboards of any kind read the same files.

## Phases

1. **Native graph kernel.** Done: storage, indexing, addressing, writes, read-outs and
   lift counting.
2. **Numerical parity.** Done for the kernel. `python/tests/test_parity.py` checks
   bit-identity on TinyStories for 1 to 3 passes, word and successor values, revision,
   accumulated and identity read-outs, and frozen graphs.
3. **Native training.** Parallel counting with deterministic reductions, and reusable
   training artefacts.
   - Done: lift counting, and the HMM's Baum-Welch (16 times faster than Python on one
     iteration).
   - Not done: the decoders (WG-002/003, and BLOCK-001's signed decoder), and the n-gram
     and class models.
4. **Standalone inference.** Load a saved model and generate without Python or the
   training corpus.
5. **Distributed execution.** Sharded counting across machines. Additive counts merge
   exactly. Smoothing, pruning, class induction and EM do not, and need coordinated
   phases.

## The signed decoder (`qlm-decode`)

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

- The contextual conjunction decoder (WG-003). It is still a research result, so it
  stays configurable in Python until it is confirmed.
- Factorised addressing and computational routing: Python prototypes first.
- The n-gram (already in Rust in the research repo, `qlm knprobs`), the class models and
  the mixture.
