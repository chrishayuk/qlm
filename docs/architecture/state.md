# State

State is what the model knows and what it is currently thinking about. QLM has **two graphs that share one identity
and one set of semantics**, with different lifecycles.

QLM currently stores both graphs. [Knotrail](knotrail.md) traverses rows
borrowed from the working graph. A traversal ends with that borrow. Keeping
a reference usable after a later edit requires QLM to check its dependencies
and revision. The proposed [execution history contract](execution-history.md)
requires preserving events needed for replay, including prediction requests
that affect subsequent computation.

| | model graph | working graph |
|---|---|---|
| holds | what was learned: representations, statistical transitions, address scorers, the readout, capabilities, semantic effects | what the current document is about: tokens, sentences, entities, quantities, collections, events, goals, results, capability occurrences, and their relations |
| lifecycle | immutable at inference; built by pre-training, extended by mid-training, merged by content identity | created per document, mutable, bounded by budgets |
| identity | content hashes: a capability's `qlm_program::capability::Id` (SHA-256 of its canonical form), a checkpoint's id, its sections | `NodeId`: the node's index in its graph |
| persistence | FBLOCK checkpoints with sections ([`../SECTIONS.md`](../SECTIONS.md)); the capability library is the section `capabilities/1` | the session |

## Identity

- **One identity for a working-graph node.** `qlm_wgraph::basics::NodeId` is the node's index.
  - `Graph::node_ref` converts it exactly to `qlm_alu::NodeId`, as the computation crates see it in `Value::Ref` and
    `qlm_store::Address::Node`.
  - `Graph::resolve` converts back and refuses a reference to a node that is not in the graph.
- **A working node may stand for a model-graph object.** `Graph::set_model_ref(n, ModelRef(hash))` records it; for
  example, a capability occurrence refers to the capability's content id.
  - **Capability nodes.** A composed session over a model with a capability library writes one `Capability` node
    per capability into its document graph when it opens (`qlm_block::ModelLibrary::write_nodes`; provenance
    Acquired, op `capabilities/1`). Bounded: the document's `max_nodes` grows by exactly the library's size.
  - **Resolution.** `ModelLibrary::resolve(ModelRef)` gives the operation the hash names (`None` for a hash the
    loaded library does not hold); `resolve_node(&graph, n)` does it for a Capability node.

## The working graph's data model (`qlm-wgraph`: `graph.rs`, `node.rs`, `state.rs`)

| part | type | semantics |
|---|---|---|
| kind | `NodeKind` | Token (added by `Graph::add`; the only kind that is ever the current position), Sentence, Entity, Quantity, Collection, Event, Result, Goal, Capability (added by `Graph::add_node`) |
| statistical features | `Features` (`TypeId → value → weight`) | uncertain evidence; accumulated by `Graph::write` with bounded mass and pruning; indexed; read by lift addressing |
| exact attributes | `TypeId → qlm_alu::Value` (integers, rationals, booleans, references) | exact state; set semantics (a write replaces); indexed by value (`with_attr`) |
| edges | `Edge { rel, dst, weight }` with a reverse index | relations: slots, `holds`, `derived_from`, `candidate`, …; `add_edge`, `set_edge` (a slot overwrite), `remove_edges`, `edges`, `incoming` |
| provenance | `Provenance { mode, by, op }` | what produced the node: Observed (stated in the text), Statistical, Supplied (ALU), Acquired (capability), Verified (a primitive standing in for a capability, with a recorded proof), UnverifiedNative (a primitive standing in with no proof); the last four are the execution labels of `qlm_program::modes`, by the same names |

**Budgets.**
- `StateBudgets { max_nodes, max_edges, max_dense_values }` are supplied by the caller.
- A graph whose budgets were never set refuses typed writes (`StateError::NoBudgets`).
- A write that would exceed a budget is refused by name.
- Statistical writes keep their own `Budgets` (`max_feat`, `prune`, `max_addr`, `max_nodes`).

**The current position.**
- The current position is the last token node.
- Typed nodes never become the query of the statistical passes.
- A graph with typed nodes interleaved predicts tokens exactly as the same graph without them. The addressing window
  (`Budgets::max_nodes`) counts token nodes, so typed nodes do not shorten it. Tests check both, including a window of
  1, 3 and 8 tokens with a typed node after every token.

## The lifecycle of a result

1. **Address.** A transformation is chosen: an ALU operation or a capability, proposed by addressing and filtered by
   types, domain and constraints, never by a gold answer.
2. **Bind.** Its inputs are bound to nodes: quantity nodes or earlier results.
3. **Execute.** It runs exactly, within its budget, or is refused.
4. **Write.** It is written as a **Result node** with:
   - an exact `value` attribute;
   - `derived_from` edges to its operands;
   - provenance: the mode, and the capability's content id when there is one.
5. **Use.** The result is indexed at once. It is addressable by exact value and by relation, and its attributes are
   features for the capability scorers (`invoke::operands`, `state_features`). A mechanism may also write statistical
   features on it (`Graph::set_features`, `qlm_wgraph::typed_features`); `LiftTyped` then addresses it through a
   lift table exactly as token nodes are addressed. Typed features are indexed apart from token features, so token
   prediction never reads them (tested with features on the token types after every token). Later transformations consume
   it, and the readout expresses it.

**The graph is the substrate, not a record.** `quantity::graph::derive_on_graph` runs the derivation enumeration
over the graph, and it is the only derivation path (the in-memory enumeration was removed on 2026-12-13;
`quantity::derive` runs the same path on a graph of its own): every operand value is read from a node's `value` attribute and every
result is written as a node before the next level reads it. A quantity changed on the graph is what every later
transformation consumes (tested). The composed session's numeric read derives this way in a **region** of the
document's graph (below) and reads its value distribution back from the goal's `candidate` edges. `qlm_block::invoke`
does the same for capabilities proposed by addressing.

## Token nodes of the block (`qlm_block::token_graph`)

Sentence, story and composed sessions write each accepted token to the working graph.
- a **Token node** through the token index (`Graph::add`: the token stream's order, with its statistical features),
  carrying the exact attribute `block.position` (its position in its sentence) and dense rows:
  - `block.address` (width q1): the token's addressing vector, what the attention reads as query and key;
  - `block.value` (width d): the token's row of the value table, what the primary read sums;
  - where the model reads them, `block.embed` (the embedding, read by first-pass states on a model with a value
    table) and `block.value.head{i}` (further head `i`'s values);
- before each sentence's first token, a **Sentence node** carrying START's rows: the query at the sentence's first
  position and the START read candidate. A story session writes END as a token node and begins the next sentence's
  node.

The block's attention is an `Address` over those nodes ([addressing.md](addressing.md), `BlockAttention`): the query
is the current token node (or the Sentence node), distances are differences in the token index. Further heads are
addressed the same way under their own relevance (`Model::head_route_on_graph`). **The reads are graph-addressed:**
the primary read, a first-pass state's embedding read and the further heads' reads are `Graph::read_dense` over the
route's nodes and weights, summing the rows stored on those nodes (a dense kernel over rows the graph supplies by
node id). The test-only array reference and the graph give the same routes, reads, readout inputs and logits bit for bit (`tests/token_graph.rs`,
`tests/graph_reads.rs`; published bc and fr included).

Budgets: at most `max_tokens` token nodes (caller-supplied; for a story session the story's own limit), one Sentence
node per token and one more (`max_nodes`), and every row on each (`max_dense_values`: `token_graph::budgets` of
`row_width`). Tokens and Sentence nodes are never written while a region is open (refused cleanly, not the panic of
`Graph::add`). A refused token changes nothing (`Session::try_push`; a story reports `StoryError::Graph`).

**One graph per document.** A composed session's base story session writes its Token and Sentence nodes into the
document's working graph through `StorySession::on_graph`, beside the Capability nodes, the slot memory's entities and the numeric
read's kept results: one graph, one identity space. The document's budgets are the stages' plus the token graph's,
stated by the caller's `max_tokens`. The numeric read's regions open and close inside a stage call, and tokens are
written only between them. The document reads its token stream from the Token nodes (`Document::tokens`,
`last_tokens`: the exact stage's context), keeping no token array on the graph path. A story on a document's graph
cannot `reset` (the graph holds one story).

### Sentence batches and migration

The incremental B5.2 retirement covered sentence and story sessions. This
change proposes removing the remaining production array reader for block
batches. Guardian should assess it against DB-46 separately. Route slots
still name positions. Story history and the derived sentence index require
their own B5.5 and B5.6 evidence. The model still uses existing fitted
policies and a Rust stage order. There is no new learning mechanism.

For each position `t`, `Model::walk_prefix` visits the same graph session
as generation. The graph contains exactly the first `t` tokens. Addressing
uses the current sentence order and query. An explicit route supplies slot
positions and weights instead. Both resolve positions to occurrence nodes,
sum values in slot order, and preserve first-pass rows for contextual reads.
Only after the consumer returns can the token become a witness for a later
position. END may be a target. Fast, Inspect and Full still decode the
same groups of up to 64 rows, with the previous reduction order.

* A supplied sentence policy needs one route per prediction. Each slot
  must use START or a visible position strictly below `t` and a finite,
  non-negative weight. Even zero-weight slots must resolve. Duplicate
  witnesses, self at `t-1`, empty routes and unnormalised mass are preserved.
  Sessions continue to refuse a whole explicit policy.
* Rust callers handling untrusted input should migrate the following
  `Model` methods, which panic on an invalid route or graph refusal.
  Use `try_execute` for `execute`, `try_execute_in_story` for
  `execute_in_story`, `try_run` for `run`, and `try_evaluate` for
  `evaluate`. For `run_in_story` use `try_execute_in_story` with
  `Mode::Full` and take its provenance. The infallible `role_features`
  and `role_inputs` helpers also require valid positions and a valid
  policy. Python reports invalid policies as `ValueError`.
  START round-trips as `-1` in Python. Validate replay edits in order with
  `Provenance::validate_route_edits`. An edit cannot address a removed slot.
* The public Rust array helpers in `qlm_block::read` are removed. Use
  `Model::read_values` on a visible prefix or a recorded intervention.
  The array comparison is available only with the test feature
  `reconstruct-fault`. Low-level score and candidate inspection on slices
  remains available. No model format or Python debt IDs change.
* Fitting takes routes from the graph and may freeze them in a read plan.
  Re-evaluation projects current table rows onto the prefix without changing
  those routes. Dense readout, optimisation, role and sufficient-statistic
  kernels still operate on indexed data. Neither the fitted parameters
  nor the plan are produced by the test reference.

For `L` target rows, each active sentence adds one Sentence node and at
most `L.saturating_sub(1)` Token nodes. Storage grows with prefix length
times `token_graph::row_width`, plus graph indexes and provenance. Feature
extraction needing separate embedding and value rows adds `d` values per
node when the ordinary graph would omit the embedding. No execution
allowance or cancellation point changes. Batch work has no separate
cancellation API.

A fresh private graph begins with an empty verified sequence. Each
append checks the actual membership, tail, predecessor, incoming and
outgoing adjacency before extending the proof. The current sentence is
a suffix of the graph's Token index. An immutable read can borrow that
suffix only from the same allocation with the expected number of nodes.
A failed check, external graph or shared writable handle requires the
ordinary edge walk. Issuing a handle revokes the proof permanently,
even after the handle is dropped. A foreign graph with equal node IDs
and revision cannot supply this proof. Dense and role writes do not
change adjacency. Prediction still checks the mutation revision below.

In a 256-target control the private graph verified 255 appends. Full
sentence-order member visits fell from 162,690 for a supplied single
slot per target and 260,610 for fitted routes to zero for both.
The reads still visited 256 and 993 addressed slots respectively.
Candidate scoring and externally editable graphs can still require
quadratic work. These counts measure traversal only.

To compare two revisions, set `QLM_HOME` to the cache containing `bc` and
`fr` and run `bash tests/release/batch/check.sh BASE HEAD NEW_DIRECTORY`.
The script checks routes, read vectors, activations, states, logits, scores
and evaluations on independent exports, then tests target and future slots
on the candidate. It requires both checkpoints and cached Cargo dependencies.
The ordinary Rust tests also edit one of two equal-valued occurrences and
exercise cold replay and the preflight boundary without external files.

### Incremental session migration

| Caller | Change |
|---|---|
| Rust sentence | Supply `Session::new(model, policy, max_tokens)` or the equivalent `ReadPath::Graph` to `on_path`. A zero limit permits START prediction only. |
| Rust graph transfer | Use `into_token_graph(self)` to consume a sentence. The live graph cannot be detached or replaced. Start a document story with `StorySession::on_graph`. |
| CLI | Prefix length bounds prediction. Generation uses the larger of prompt length and the requested total length. Session scoring uses input length including END. The existing benchmark cutoff is unchanged. |
| Python | Supply `BlockModel.session(max_tokens=n)`. Explicit `read_path="array"` raises ValueError for sentences and stories. Composed `Model.session` keeps its interface. |

The caller's budget bounds graph rows and nodes. Moving a sentence from
arrays to a graph increases storage by the rows described above. The
session reads token IDs and rows at addressed occurrences. Only a call
to `Session::tokens()` materialises the borrowed word slice. A verified
append can extend that projection. After sharing a writable handle the
caller receives a fresh projection if the old slice differs from the
graph. The projection never supplies prediction or fitting. The
stored role filters and first-pass states live on nodes. At END the
story records the origin and admission on the closing sentence, then
starts a sentence in the same graph. This preserves the previous nodes,
clears sentence-local history and invalidates the previous prediction.

A warm result also depends on graph writes that leave the prefix length
unchanged. Under the test-only writable handle, changing only a successor
left cached logits stale before this change. The prediction now checks
`Graph::mutation_revision` for both logits and readout inputs. A temporary
or unrelated write can force a recomputation. This local cache check
does not add a replay version or grant public write access.

`tests/cases/token_sequence.rs` exercises reordering, changed membership,
restoration, unrelated edits and shuffled allocation. Compare both warm
and fresh rows. `tests/token_graph.rs` retains the direct array reference
under the existing development-only feature, including both published
models when available. Python compares every logit byte, route, history
entry, greedy choice and score with frozen array results from `5cd4f92d`
on macOS arm64. Reproducing those digests requires the same cached
checkpoints and numerical environment. No checkpoint format changes.

The arm64 macOS pins remain mandatory on that platform. Linux CI also
builds the pre-migration release from an isolated checkout and compares
every trace and greedy score exactly on the same runner. A cross-platform
hash discrepancy by itself cannot separate a graph change from numerical
differences between hosts. Never use the candidate to supply an oracle.
A missing oracle outside the pinned platform, mismatched binary path or
wrong source revision fails the test. To repeat on Linux, from the root
of a full clone with the published checkpoints cached, use a fresh directory.

```sh
ref=$(mktemp -d)
git clone --local --no-checkout . "$ref/src"
git -C "$ref/src" checkout --detach 5cd4f92d035c6fe7a940428cdc7b5d0e39f0eeb3
(cd "$ref/src" && cargo build --release --locked -p qlm-python)
cp -R "$ref/src/crates/qlm-python/python/qlm" "$ref/qlm"
cp "$ref/src/target/release/libqlm.so" "$ref/qlm/_engine.so"
QLM_ARRAY_REFERENCE="$ref" make test-py
```

## Dense node features (`qlm-wgraph`: `dense.rs`, `dense_address.rs`, `linalg.rs`)

Fixed-width `f64` vectors on nodes, beside the sparse features (engine requirement 6). They are part of the graph's
state and follow its rules; no mechanism keeps a private representation store.
- **Storage.** `Graph::declare_dense(name, width)` declares a dense type once per graph (the same width again returns
  its id; another width, or 0, is refused). Per type, the rows are one contiguous row-major `Vec<f64>` with a node →
  row map: never one edge or attribute per component. `set_dense(n, t, v)` writes or overwrites a vector; `dense(n, t)`
  reads it.
- **Any producer, any node.** Any node kind may carry dense features, token nodes included. A block pass is one
  producer among others (a factorisation, a capability, a fixture); none defines what a dense feature is, and no
  language-model width appears in `qlm-wgraph`. The working graph's own lift prediction (`Graph::run`, `dist`) never
  reads dense features (tested with a vector on every token node); the block's attention does (below).
- **Budgets.** Writes need budgets. A new row counts its width against `max_dense_values` of the current scope (the
  innermost open region's, or the graph's); an overwrite adds nothing. A wrong length, a non-finite value or an
  undeclared type is refused, and a refused write changes nothing.
- **Regions.** Inside a region only the region's nodes can be written. A discard releases the region's rows; a commit
  keeps the rows of kept nodes under their new ids, releases the others, and must fit the enclosing scope's
  `max_dense_values`.
- **Read and transform.** `DenseBilinear` addresses by dense features ([addressing.md](addressing.md)). `normalise`
  turns the scores into weights; `read_dense(weights, t)` returns `Σ w_j x_j`. `Matrix::apply` (`x · M`) transforms,
  and `set_dense_transformed` writes the result back on a node, where later addressing and reads find it (tested over
  two successive rounds). The matrices are supplied: learning them is out of scope here.

Parity: `crates/qlm-wgraph/tests/dense.rs` and `python/tests/test_dense.py` reproduce a seeded synthetic reference
(`tests/fixtures/dense_read_synth.json`: scores, softmax weights, read and transformed output) to 1e-12.

## Regions: bounded lifetimes for temporary computation

`qlm_wgraph::region`. A question, a hypothesis or a search opens a region on the document graph. Candidate
derivations, alternative bindings and intermediate results are made in it, under the region's own budgets. Closing it
**commits** selected nodes into the enclosing scope or **discards** the rest, which releases their storage. No
mechanism keeps a private graph for temporary state.
- **Lifetime.** Regions nest and close innermost first. A region's nodes occupy the ids from its start, and token
  nodes cannot be added while one is open.
- **Isolation.** While a region is open only its own nodes can be written. They may point at nodes outside it, so
  every reference to a node outside the region stays valid whatever happens to the region. Token-feature writes
  (`Graph::write`, token nodes only) and the token passes (`run`, `dist`, `story_probs`) are refused while a region
  is open. A `Ref` attribute, like an edge, must name a node already in the graph.
- **Reference validity and provenance.** A commit keeps the selected nodes and everything they reach in the region
  (edges and `Ref` attributes): a kept result keeps what it was derived from. Kept nodes are compacted in order, and a
  `Remap` translates ids; edges and `Ref` attributes are rewritten. Indexes (attributes, reverse edges) and dense
  rows follow.
- **Bounds and atomicity.** A commit must fit the enclosing scope's budgets. A refused commit changes nothing.

The numeric read opens one region per read. It keeps the Goal, linked to the selected derivation (the most probable
derivation of the most probable said value), with its operands; it releases the alternatives. A read keeps at most
2·depth + 2 nodes, and the session's document budget includes that bound for every pushed id. The read's output is
unchanged (every compose and checkpoint parity suite passes).

**The composed session's document** (`compose::Document`) is the per-document state every stage reads: the token
stream, the tokens seen, the word stream and a working graph. The exact and evidence stages keep no copy of the token
stream. The slot memory is Entity nodes with `slot/<class>` edges in the document's graph (one `SharedGraph`, tested
at the composition level), overwritten on write. On the graph read path the token stream is the graph's Token nodes
(above). Still transitional: the word stream is a vector beside the graph, the tokens-seen set an index beside it,
and the slot session keeps its own short `recent` and `span` buffers.

Implemented for quantities in `qlm_block::quantity::graph`:
- `write_records`;
- `derive_on_graph`, the one derivation path (also the Python binding `qlm.capabilities.derive_on_graph`), where the
  goal's `candidate` edges carry the derivation probabilities;
- `answer_values`, which equals the derivation set's own distribution exactly.

## Rules

- Contextual information lives in the working graph. **No private per-document stores** and no private copies of the
  token stream. The existing ones are transitional ([status.md](status.md)).
- Exact values are `qlm_alu::Value`. Uncertainty is a weight on an edge or a feature, never a rounded exact value.

### Story readout after reset and origin edits (B5.5)

A reset starts a different graph. The first four nodes and token
revision can match those of the old prompt exactly while the first
word differs. A provenance write within one graph can also change the
decay weights without changing the token revision. Both cases defeated
the old cache. The reset now forgets the fold. The next read derives
both suffixes, the previous token and decay inputs from one ordered
sequence. Incremental advance requires a matching prefix of node IDs,
tokens and, only for policies consuming them, origins. Otherwise the
same fold starts empty. Each read checks O(document length) inputs.
The Rust TokenGraph::sync_tokens shortcut has been removed. Use the
graph's token_sequence and check every consumed input before reuse.

In story_index compare warm predictions with fresh sessions, restore
the input, and repeat the provenance intervention with no origin
filter. The intervention changes only the token's origin. Sentence
provenance and admission remain separate dependencies. This fixes
decay reuse. Keep B5.5 open for history and admission under membership
edits, and use logged edits for durable reconstruction.
