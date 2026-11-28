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
| `qlm-python` | Python bindings (`import qlm`): `Graph`, `Program`, `LiftTable`, `count_lift` | implemented |
| `qlm-format` | portable model serialisation (vocabulary, tables, programs, provenance) | next |
| `qlm-runtime` | inference sessions, scheduling, budgets, sampling | next |
| `qlm-ir` | a declarative representation of a model's operations (QLIR) | designed later, when the operation set settles |
| `qlm-train` | statistical learning and structure selection, natively | after kernel parity |
| `qlm-distributed` | sharded counting with deterministic reduction; model shards | later |
| `qlm-hub` | Hugging Face Hub distribution | with `qlm-format` |
| `qlm-server`, `qlm-cli` | inference API, command line | later |

## Phases

1. **Native graph kernel.** Done: storage, indexing, addressing, writes, read-outs and
   lift counting.
2. **Numerical parity.** Done for the kernel. `python/tests/test_parity.py` checks
   bit-identity on TinyStories for 1 to 3 passes, word and successor values, revision,
   accumulated and identity read-outs, and frozen graphs.
3. **Native training.** Parallel counting with deterministic reductions, and reusable
   training artefacts. Lift counting is done. The decoders (WG-002/003) and the n-gram
   and class models are not.
4. **Standalone inference.** Load a saved model and generate without Python or the
   training corpus.
5. **Distributed execution.** Sharded counting across machines. Additive counts merge
   exactly. Smoothing, pruning, class induction and EM do not, and need coordinated
   phases.

## Not yet in the engine

- The contextual conjunction decoder (WG-003). It is still a research result, so it
  stays configurable in Python until it is confirmed.
- Factorised addressing and computational routing: Python prototypes first.
- The n-gram (already in Rust in the research repo, `qlm knprobs`), the class models and
  the mixture.
