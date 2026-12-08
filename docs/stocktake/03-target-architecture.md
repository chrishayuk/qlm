# Target architecture: graph-native QLM (proposal for review, 2026-12-08)

> QLM learns representations, relationships and executable transformations. It addresses and applies those
> transformations over a working graph to produce predictions.

This is a requirement, not one direction among several. It is informed by what the research established (the findings register, kept in q-lm-arch): the
graph pays when its nodes are exact, typed objects and its transformations execute. It has not paid as a store of
re-addressable statistical features. So the target is a **richer graph**, holding uncertain statistical representations
and exact typed state side by side. It is not a return to the token-only working graph.

**Principles**
1. Everything meaningful is addressable.
2. Attention is addressing.
3. Capabilities are executable graph structures.
4. Computation transforms state: results are written and later steps can address them, rather than only shifting output
   probabilities.
5. Learning changes the model graph; inference changes the working graph.
6. Generation expresses the computational state.

## 1. Two graphs, one identity and semantics

| | model graph | working graph |
|---|---|---|
| holds | what was learned: representations, statistical transitions, address scorers, readout, capabilities, semantic effects | what the model is currently thinking about: token, sentence, entity, quantity, collection, event, result and goal nodes and their relations |
| lifecycle | immutable at inference; built by pre-training, extended by mid-training, merged by content identity | created per document, mutable, bounded by budgets, discarded or checkpointed with the session |
| identity | content-addressed: `CapId` (existing sha256, `qlm-program/1` semantics); checkpoint section ids | `NodeId` (one per working node, any kind). The existing `qlm_alu::NodeId`, `Value::Ref` and `Address::Node` become this identity in fact |
| persistence | FBLOCK checkpoint with sections (the one model format) | session state (later) |

A working node may refer to a model-graph object: a capability occurrence refers to `CapId`, and a token node refers
to its vocabulary row. The reference is a typed value: `Ref::Model(CapId | Row)` or `Ref::Node(NodeId)`.

## 2. The working graph's data model (an extension of `qlm-wgraph::Graph`)

A node carries:
- `kind`: Token, Sentence, Entity, Quantity, Collection, Event, Result, Goal or Capability. Today only Token exists.
- **Statistical features:** the existing `Features` (typed, sparse, weighted, indexed). These are unchanged, so the
  lift-table code keeps working.
- **Exact attributes:** `TypeId → qlm_alu::Value` (Int, Bool, Ref, ...), indexed by exact value. These are what exact
  addressing and capabilities consume.
- **Edges:** `(rel: TypeId, dst: NodeId, weight, provenance)`, with a reverse index. Slots, holds and derived_from are
  edges.
- **Provenance:** for each node, which operation, which pass and which mode (supplied / acquired / verified /
  statistical) produced it.

Writes come in two modes: **accumulate** (statistical, as today) and **set** (exact state: a slot overwrite, a
collection update). Every write is bounded by the existing `Budgets`.

## 3. The cycle: five operations, one contract each

| operation | contract | implementations (existing code that becomes an implementation) |
|---|---|---|
| **Address** | `score(graph, query, candidates) → [(NodeRef, weight)]`; normalisation (softmax / top-k) is a shared step | Lift (`wgraph::lift`); Bilinear (block address/attention, keys from the model graph); Exact (index lookup on an attribute or edge); Counted (a smoothed hit rate is a lift); Recency/distance (a distance feature, not a separate decay); **Capability** (a learned key from the language state proposes; type, definedness and constraint checks against the state filter, never the gold answer) |
| **Read** | `read(graph, addressed, what) → Distribution or Values` | Word/Successor/Class (existing); edge target; attribute value; embedding row |
| **Transform** | `apply(inputs) → outputs`, exact or statistical | ALU op; capability call (`qlm_program::exec`, with a memory view of the graph); value transform (H2x); interaction (INT); comparison |
| **Write** | `write(graph, node or new node, type, value or edge, mode, provenance)` | `Graph::write` (accumulate), plus set mode and `add_node(kind)` |
| **Stop / next** | which operation runs next and when to stop | phase 1: the fixed schedule (the current pipeline order). Later: a learned policy and STOP (the v3 loop result) |

**Readout** is a log-linear combination of reads of the final state. The current mixtures and gates become one
**weighted selection** contract: weights may be fixed, counted or EM-fitted, as they are today.

## 4. A result's lifecycle

A capability is addressed (a proposal from the language state, filtered by types and constraints). Its inputs are
bound to quantity nodes through edges. It executes exactly and within budget.

Its value is then written as a **Result node** carrying:
- an exact attribute (the value);
- `derived_from` edges to the operands;
- a `by` reference to `CapId`;
- a mode (supplied / acquired / verified).

The result is indexed at once. It can be addressed by later passes (exact, lift, bilinear on its value token's
representation), consumed by later capabilities, and expressed by the readout. Nothing is recomputed from re-parsed
text.

## 5. Where every current mechanism goes

**F** fundamental; **O** an efficient implementation of a fundamental operation (kept); **T** transitional (kept until
replaced, with parity); **D** drift (retired after migration).

| mechanism | becomes | class |
|---|---|---|
| embeddings (PPMI/SVD), HMM roles | model-graph representations; token-node features | F |
| bilinear attention, learned attention step, story read by distance | Address: Bilinear (with distance as a feature) | F / O |
| lift tables, PMI triggers, counted gates | Address: Lift / Counted | F / O |
| KN5 memory, exact memory, char n-gram | model-graph transition statistics read as readout components | O |
| value transforms H2x, INT | Transform (statistical) | F |
| readout, open-vocabulary spelling | readout (expression) | F |
| slot state, reverse links, focus | entity nodes and relation edges; Address: Exact + recency | F (now T) |
| quantity records, derivations | quantity nodes; ALU / capability Transform; Result nodes | F (now T) |
| collection read | collection nodes and holds edges | F (now T) |
| Boolean read, comparison | Transform (comparison) → Result node (Bool) | F (now T) |
| capability library, program graphs | model-graph capability nodes (content-addressed) | F |
| synth `address::select` (needs expected outputs) | acquisition-time only; inference uses Address: Capability | F (learning) |
| semantic effect documents, evidence merging | model-graph effect nodes; merge = union by content | F |
| entity mask, name consistency | identity of entity nodes (new vs known) | T → F |
| span copy, spell memory, the 9 private stores, 6+ token histories | the working graph's token and sentence nodes | D |
| compose's fixed stage list, Python wrapper layers | phase 1 schedule; then Stop/next | T |
| gate families (7), mask term ×2, question frame ×2, recency ×3 | one weighted-selection contract, one implementation of each | D (duplicates) |

## 6. Crate layering (dependencies reviewed; no new crate)

```
qlm-alu (Value, NodeId)  ─┬─> qlm-store ─> qlm-step ─> qlm-program (CapId, exec) ─> qlm-synth (acquisition)
                          └─> qlm-wgraph (working graph: nodes of any kind, features, attributes, edges, Address/Read/Write)
qlm-block (the language model) ─> qlm-wgraph + qlm-program   (the cycle, transforms, readout, schedule)
```

- `qlm-wgraph` today has no qlm dependency. It gains `qlm-alu`, the lowest crate, already declared as the shared
  identity. It stays free of execution: Transforms that execute are composed in `qlm-block`.
- `qlm-block` gains `qlm-wgraph` and `qlm-program`. Nothing depends back on `qlm-block`.
- `qlm-synth` remains acquisition only.

## 7. Learning

Learning does not change in phase 1. Every existing algorithm remains:
- counting, PPMI/SVD, Baum-Welch;
- local attention credit through the frozen readout;
- penalised log-linear fits;
- EM;
- exact program search;
- semantic acquisition.

What changes is where its outputs live (model-graph objects) and what its inputs read (working-graph state instead of
private stores). Learned scheduling and stopping come last.

## 8. What this does not decide

- whether graph state helps capability addressing. That is the research gate (08, G3);
- the term and rational layout (an open mid-training engine decision);
- whether FBLOCK's token positions become working-graph token nodes physically or through a view. The proposal is a
  view first (O), with parity, and physical later if useful.
