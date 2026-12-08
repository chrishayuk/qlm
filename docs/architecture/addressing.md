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
| `Same`, `HasValue` | exact identity: an equal attribute value | `qlm_wgraph::address` | implemented |
| `Follow`, `Back` | relations: edges forwards and backwards | `qlm_wgraph::address` | implemented |
| `DenseBilinear` | bilinear relevance over dense node features: `(q_from · Q) · (k_j · K) + bias[bucket_j]`; candidates are the nodes carrying type `k` other than `from` (optionally only earlier ones, `causal`); the bias is indexed by the candidate's integer attribute (none when it is missing or out of range); `Q`, `K` and the bias are supplied | `qlm_wgraph::dense_address` (Python `Graph.address_dense`) | implemented (parity with a synthetic reference to 1e-12) |
| bilinear attention | learned bilinear relevance (`(q M)·k + band biases`) over representations; distance as a feature | `qlm_block::address` | to be wrapped as an `Address` implementation |
| story read by distance | bilinear addressing of earlier sentences | `qlm_block::story` | to be wrapped |
| counted relevance | a smoothed hit rate (a lift) | `qlm_block::counted_gate` | to be wrapped |
| capability proposal | a score vector over capabilities from any scorer (counted keys over the goal's words and the typed state's features, `invoke::CountedKeys`; static similarity; later ones); arity, declared domains and definedness from the state filter them, **never the gold answer** | `qlm_block::invoke` | implemented; G3 (2026-12-08) found graph-state features add nothing over words on fresh items, and whole-question addressing does not decompose compositions |

**Acquisition-time selection** (`qlm_synth::address::select`, behaviour rows, sub-goal refutation) checks candidates
against a task's examples. It is learning, not inference addressing. At inference there are no examples. The research
result that selection works by executing candidates against the state (MID-ADDRESS: 38/48 sealed, against an oracle of
39) carries over only through checks that need no gold answer.

## Rules

- New addressing is a new `Address` implementation. It is not a new private lookup.
- Recency and distance are features of the query or the candidates, not separate decay mechanisms.
- Identity beats similarity for binding. Where an exact identity exists (an entity node), use exact or relation
  addressing; similarity is for when it does not.
