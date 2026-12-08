# Addressing

Addressing finds what is relevant to the current state: information (nodes) or computation (capabilities).
**Attention is addressing.** There is one contract and several scoring implementations. The scoring algorithms differ
for good reasons: exact identity, statistical association, semantic similarity and executable constraints are different
kinds of evidence.

## The contract (`qlm_wgraph::address`)

```rust
pub trait Address {
    /// Scores nodes for the query node `from`, highest first, ties by node id.
    fn address(&self, g: &mut Graph, from: NodeId) -> Vec<(NodeId, f64)>;
}
pub fn normalise(scored: &[(NodeId, f64)], norm: Norm) -> Vec<(NodeId, f64)>; // Raw | Sum | Softmax{temperature} | TopK(k)
```

Scores are unnormalised and deterministic. Turning them into read weights is one shared step, `normalise`.

## Implementations

| scorer | evidence | where | status |
|---|---|---|---|
| `Lift` | statistical association: `from`'s q-features meet earlier nodes' k-features through a counted lift table | `qlm_wgraph::address::Lift` (= `Graph::address`, parity with the Python reference) | implemented |
| `LiftTyped` | the same lift scoring over statistical features written on typed nodes, through a separate typed index | `qlm_wgraph::typed_features` (= `Graph::address_typed`) | implemented |
| `Same`, `HasValue` | exact identity: an equal attribute value | `qlm_wgraph::address` | implemented |
| `Follow`, `Back` | relations: edges forwards and backwards | `qlm_wgraph::address` | implemented |
| `DenseBilinear` | bilinear relevance over dense node features: `(q_from · Q) · (k_j · K) + bias[bucket_j]`; candidates are the nodes carrying type `k` other than `from` (optionally only earlier ones, `causal`); the bias is indexed by the candidate's integer attribute (none when it is missing or out of range); `Q`, `K` and the bias are supplied | `qlm_wgraph::dense_address` (Python `Graph.address_dense`) | implemented (parity with a synthetic reference to 1e-12) |
| bilinear attention (`BlockAttention`) | learned bilinear relevance `(q M)·k + bb[band] + q·qb[band]` between the query node's and each candidate's addressing row (dense type `block.address` on Token nodes, START's on the Sentence node); the band is the query-candidate distance in the graph's token index; candidates are the sentence's earlier token nodes (optionally windowed), and optionally the query itself (distance 0) and the Sentence node as START | `qlm_block::token_graph` (an `Address`; `Model::route_on_graph` turns its scores into the route); the arithmetic is `Addressing::{query, key_score, pair_score}`, shared with the array path | implemented for the session's primary route and its further heads' routes (`Model::head_route_on_graph`); the reads through these routes are `Graph::read_dense` over the routed nodes' value rows (`block.value`, `block.embed`, `block.value.head{i}`). Bit-identical scores, routes, reads, readout inputs and logits to the array path (`Addressing::scores`, `route_at`, `head_route`, `read::read`) on synthetic models and the published bc and fr. Not `DenseBilinear`: its content term is `DenseBilinear` with `Q = M`, `K = I` (bit for bit, tested), but its per-candidate attribute bias cannot express a band that depends on the query-candidate distance (and, with `qb`, on the query) |
| story read by distance | bilinear addressing of earlier sentences | `qlm_block::story` | to be wrapped |
| counted relevance | a smoothed hit rate (a lift) | `qlm_block::counted_gate` | to be wrapped |
| capability proposal | a score vector over capabilities from any scorer (counted keys over the goal's words and the typed state's features, `invoke::CountedKeys`; static similarity; later ones); arity, declared domains and definedness from the state filter them, **never the gold answer** | `qlm_block::invoke` | implemented; G3 (2026-12-08) found graph-state features add nothing over words on fresh items, and whole-question addressing does not decompose compositions |
| capability address over Capability nodes | a counted table P(capability \| state features), class A, fitted from execution records (the cycle's Accepted chains, or supplied traces); features in named families read from the graph and the partial derivation (index-free, value-free); candidates are the graph's Capability nodes resolved through the model's library | `qlm_block::capability_address` (`CapabilityNodes` is the `Address`; `CapabilityAddress::cycle_scorer` / `score_graph` feed the cycle and `invoke_step`); Python `qlm.capabilities.fit_capability_address`, `run_cycle(invoke={"address": table})` | implemented (engine tests, curriculum library: held-out inputs mean rank 4.8 of 32 against 16.5 uniform; held-out programs 7.2) |

**The read follows the address.** What an address selects is read from the selected nodes: the block's reads are
`Graph::read_dense` over the route's (node, weight) pairs, summing the value rows stored on those nodes
(`qlm_block::token_graph`, `read.rs`). The route's weights come from the attention configuration's selection and
weighting (the block's own, bit-identical to the array path), not yet from `normalise`; the route still names sentence
positions, mapped back to the sentence's nodes.

**Acquisition-time selection** (`qlm_synth::address::select`, behaviour rows, sub-goal refutation) checks candidates
against a task's examples. It is learning, not inference addressing. At inference there are no examples. The research
result that selection works by executing candidates against the state (MID-ADDRESS: 38/48 sealed, against an oracle of
39) carries over only through checks that need no gold answer.

## Rules

- New addressing is a new `Address` implementation. It is not a new private lookup.
- Recency and distance are features of the query or the candidates, not separate decay mechanisms.
- Identity beats similarity for binding. Where an exact identity exists (an entity node), use exact or relation
  addressing; similarity is for when it does not.
