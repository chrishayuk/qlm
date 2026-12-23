# Addressing

Addressing finds what is relevant to the current state: information (nodes) or computation (capabilities).
**Attention is addressing.** There is one contract and several scoring implementations. The scoring algorithms differ
for good reasons: exact identity, statistical association, semantic similarity and executable constraints are different
kinds of evidence.

## The contract (`qlm_wgraph::address`)

```rust
pub trait Address<E = StateError> {
    /// Scores nodes for the query node `from`, highest first, ties by node id.
    fn address(&self, g: &mut Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, E>;
}
pub fn normalise(scored: &[(NodeId, f64)], norm: Norm) -> Result<Vec<(NodeId, f64)>, String>; // Raw | Sum | Softmax{temperature} | TopK(k)
```

Scores are unnormalised and deterministic. Turning them into read weights is one shared step, `normalise`.

A successful query can return an empty list. A refused query returns a typed error.
Rust callers must now handle the result. The Python bindings raise on scoring errors.
Capability addressing preserves candidate resolution and eligibility errors separately.
A stale Invoke extension counts as an undecided cut. Other branches can continue.
A malformed dependency still fails the query.

Whole-graph `state_features` now counts the same valued, eligible operands that invocation
can use. Rejected and valueless quantities and stale results previously affected these
counts. This changes features exposed by the Python binding and can change fitted tables
and predictions on graphs containing those nodes. Counts on fully eligible graphs are unchanged.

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

## ADDRESS-MIN-001 acceptance direction (18 December 2026)

This is the provisional contract for convergence. Today's Address returns scored node
ids. The counterexamples exercise graph primitives with supplied facts. They do not
implement a learned query constructor or imply that one score or one hop will suffice.

A query binds directed roles and specifies scope, snapshot and result semantics. Keep
identity independent of display words. Resolve authoritative versions, withdrawals and
dependency validity before filtering by a mutable role or projecting an answer. A valid
historical occurrence may be ineligible now. Return occurrence and edge witnesses,
source revision, operation identity and ordered dependency revisions where applicable.

| Requested meaning | Correct result |
|---|---|
| Single fact | One justified binding, an explicit absence, or unresolved alternatives if the evidence cannot decide. |
| Simultaneous facts | All compatible facts in scope. Normalising competing probabilities over them would imply a false choice. |
| Aggregation | A transformation of compatible facts with explicit membership, duplicate policy and provenance. Keep mutually exclusive assignments separate. |
| Unresolved interpretations | Preserve each admissible assignment with its own support until later evidence changes it. A stable tie order does not resolve identity. |

Observe candidate discovery, arbitration, extraction and settlement separately. Test
the surface answer, occurrence, relation and dependency independently. When a stage
is unobservable record that limitation instead of inferring success from a matching word.

Permanent Rust cases in `crates/qlm-block/tests/effects_support/address_min.rs` exercise
ambiguous names with a role swap and deletion, inverse lookup after replacement, and
a superseded operand returning to the same value. The test supplies the read sequence.
Automatic enforcement across ordinary reads, tombstones, general snapshot queries
and text-to-graph construction remain open. See [principles §2.7](principles.md).

## ADDRESS-001 acceptance for an acquired reference

Computational equivalence must never imply referential equivalence. The open
requirement is for a capability to return a reference on the shared graph.
A subsequent capability must be able to follow a directed relationship or
request the payload when it needs it. Each use needs its own ordered
dependencies, source occurrence, role, scope, revision and provenance.
Prediction may combine equal outcomes while future operations can still
distinguish their sources.

This remains open ([LI-11](status.md#lost-identity-register)). The selected
read currently produces a word row. Its borrowed support view expires with
the graph borrow. Neither that view nor the presence of historical selection
links demonstrates that an operation used the selected member.

* Use ordinary graph execution. Confirm the producer resolves a member and
  stop if it only selects a source. No injected choice or diagnostic lookup
  can supply the next operation's operand.
* With equal forms and distinguishable consequences, exchange membership
  and payload independently. The double exchange should restore the answer
  while changing which occurrence the consumer uses. Trace the actual
  operand and the first demand for its payload.
* Correct one of two equal observations. Only uses requiring current support
  from the old version should lose eligibility. A pinned historical use should
  still resolve that version. Check an independent use and restore exactly.
* Reconstruct in a fresh process from model, logged input and edits. Compare
  logical provenance, dependencies and prediction bits. Repeating the original
  query cannot demonstrate reference continuity.
* Count shared executions separately. Retained Result reuse requires the same
  operation, level and eligible ordered operands. Equal payloads alone do not
  meet that test.

The separate D4 wake control changes when missing evidence becomes available.
Compare resolving a pending binding before versus after the sentence boundary.
Trace whether the existing graph lifecycle wakes the binding and creates the
expected versions. ADDRESS-001 supplies all inputs before use.

### What the current primitives establish

| Operation | Existing contract | Remaining gap |
|---|---|---|
| Address | `WeightedPath::scores` on selection and membership relations identifies weighted source and Token endpoints. `Graph::node_ref` wraps an existing node ID. | The fitted member projection produces word weights. It does not return a newly addressed occurrence as the output of an acquired program. |
| Bind | `cycle::identity` records identity revisions and checks uses through `read_under_identity`. The graph checks referenced nodes on attribute writes. | A graph-local `Value::Ref` alone does not pin the directed support, version or scope. The selected read writes no resolved member. |
| Dereference | `Graph::resolve` checks that an index exists. The ALU can compare references. The store accepts node addresses for supplied memory. | Program invocation has no live working-graph memory argument. Resolving an index or comparing two references cannot request a graph payload under the consumer's dependencies. |
| Compose | `invoke_step` and the cycle can re-address a valued Result. They bind operands from existing value attributes. | A supplied reference literal or forwarded argument would show transport only. The integer examples in `qlm_synth::task` do not specify a graph-derived reference. No ordinary path here establishes a new member choice followed by a demand from a second acquired capability. |

These are requirements on the shared graph, selection and program executor.
A separate lookup in the evaluation harness cannot satisfy them.

## ADDRESS-001 • inspect an ordinary use

An identity revision already records an owner and its directed candidates.
The numeric read resolves a singleton on the working graph and uses the
addressed Result itself as an operand. A settled slot uses the same identity
resolution for its entities. A use pins its revision through the ordinary
dependency writer. No new counter or payload copy is needed.

- `cycle::identity::reference::uses(g, consumer)` reads the ordered owner
  and revision pairs on a Goal, effect or derived Result. It preserves
  repeated uses and historical candidates. Slot effects put the holder
  before the target. The list on a Goal covers resolved references only.
  Its offsets need not be operand indices. Check the read's ordered
  operands and candidate derivations separately.
- `reference::target(g, revision)` checks the exact current singleton and
  endpoint eligibility. A stale revision cannot follow the next head.
  A multi-candidate revision remains unresolved. Check the consumer's
  own eligibility separately before using it.
- A legal quantity edit creates a new mention version. A repoint revises
  the owner even when the value or endpoint repeats. Historical
  inspection remains possible. Raw attribute replacement lies outside
  the session contract.

The numeric test supplies the same continuation in statistical and
observed mode. In the statistical case an earlier Goal's Result appears
in the next Goal's operands and as an ordered input to a new candidate.
The observed control uses the mention. For each mode two fresh processes
receive only the logged read and push inputs, reconstruct on the same
fixture and compare the ordered witnesses, read account and row bits.
The engine's own replay comparison also checks the graph. The continuation
is supplied. The test makes no claim about greedy generation, an acquired
member selector or a checkpoint-independent session file format.

```sh
cargo test -p qlm-block --test compose_numeric ordinary_result_use
cargo test -p qlm-block --test compose_sections late_bindings_check
cargo test -p qlm-block --test invoke each_consumer_role
```

### Historical negative control and remaining loss

On 1be27eb7, all four accepted explicit test binds diverged on session
replay. They wrote directly through the fault interface without a
transition. The removed operations were `bind` and `materialise`. The
unclassified `identity.reference`, `identity.payload`, `use.value_source`
and `use.value_revision` fields and the per-attribute counters were
removed with them. Ordinary reads use the existing classified dependency
relations. The cold test asserts an empty unclassified set.

Engine retains LI-11 until an ordinary acquired computation selects a
member and an independently acquired consumer uses that reference after
pooling and reconstruction. A numeric read of an already resolved
Result only verifies part of that contract.

### Repointing a committed use

Before a session changes a mention, follow reverse dependency edges from
the current identity revision, or from the mention if still unidentified.
A committed dependent Result protects that use. The edit returns
`MentionEditError::Committed` before either the revision or the log changes.
The same rule applies to slot and quantity identities, including an edit
which would assign the same endpoint a fresh revision. A peer mention
of the very same Result remains independently editable. Uncommitted uses
remain in history and leave the current operand list when invalidated.

The guard traverses each reachable node once. The graph limits bound the
visited set and work list. Direct mutation through the raw graph interface
bypasses session guards. A committed descendant can remain eligible after
such an overwrite. Engine owns this limitation until protected writes are
enforced at the underlying mutation boundary or callers lose raw access.
