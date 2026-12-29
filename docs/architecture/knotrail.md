# Knotrail and QLM responsibilities

Knotrail is the preferred structural graph infrastructure for QLM. This [#322](remediation-322.md) register tracks migration from QLM `4b15b049`. Each change requires its own independent review, passing checks and human approval. A planned boundary does not authorise a runtime or persistence change.

**QLM must justify every implementation of graph storage, traversal, indexing, mutation, identity or transaction management outside Knotrail. Knotrail must remain independent of QLM's language, mathematical and cognitive semantics.**

Apply this rule to existing implementations as they are reviewed and to every new or changed graph operation. A generic primitive must have a contract that can be stated and tested without QLM. An ordered visitor can preserve a caller's exact multiplication order. Whether a weight expresses evidence, and which outcomes it may support, remain QLM decisions.

QLM is an ordinary external consumer of Knotrail. It uses the released crate through its documented public API, in
production code, tests, benchmarks and tools. It has no path, patch, fork, vendored file or development revision of
Knotrail, reads no storage below the API, and never changes Knotrail to finish a migration. A capability that exists
only inside Knotrail, or not at all, goes to the [upstream gaps](remediation-0101.md#upstream-gaps), and QLM keeps
the least code that it needs until a release has it. CI runs
[knotrail_boundary.py](../../scripts/architecture/knotrail_boundary.py), which refuses other sources, a range of
versions, a redirected source, a direct SQLite dependency and an included Knotrail file.

Apply the proposed [model, working state and execution-history contract](execution-history.md) to edits, checkpoints and replay.

## What a review must establish

1. Name the authoritative implementation, its callers, stored state and alternative paths. Link the corresponding [completion entries](completion.md) and distinguish the structural operation from its semantic use.
2. For each implementation retained in QLM, show the semantic requirement, missing structural guarantee, or compatibility obligation. For an optimisation, identify its authoritative input and exact comparison path. Record an owner, an exit test and the condition that invalidates reuse. A speed claim alone cannot justify a second authority.
3. For Knotrail, show a non-language example and check the dependency direction. Its structural operations may carry opaque identities, types and scores. They must work without importing QLM or deciding word eligibility, admission, attention policy, meaning, commitment, scheduling or acquisition.
4. Identify the path deleted. Prove that the retained path controls its consumers under an intervention. Compare witnesses, errors, later computation, replay and physical work against the base. Record both a machinery delta and a separate historical-policy delta. Guardian awards credit only against the original exit tests.

## Retirement register

Engine owns the QLM side. Knotrail owns reusable structural contracts. Delivery records the upstream pin, QLM base, candidate, independent evidence, removed path and verified main revision for each increment. Keep an exact dependency revision and lockfile, disable defaults and verify the resolved feature set. A migration must delete the superseded production path. Retain any comparator in tests only.

| Phase | QLM implementation under review | Knotrail boundary and status | Gate for retirement |
|---|---|---|---|
| 1 | Walk expansion in policies.rs | ScoredRow and visit, merged in #377 and #378 | Delete the private expansion loop. Verify both row providers and exact path, refusal and numerical order on main. |
| 2 | Incoming groups, relation and occurrence indexes | W09 uses incident::Incoming and W08 uses outgoing::Outgoing. Occurrence indexes remain local | Preserve incident ordinals and stable edge identity, including equal edges. Require metered, interruptible typed reads. See the counterexample below. |
| 3 | Node references and revision history | Structural identity and revision pins, open | Demonstrate independent edits to equal values and reject stale uses across rollback, branching and local ID reuse. |
| 4 | Mutation journal and region undo | W15 uses undo::attempt for typed edits. Region lifetime and durable publication remain open | No partial effects on cancellation, failure or restart. Charge unsuccessful work, index maintenance and rollback. |
| 5 | Context, story and deferred-result reconstruction | Structural dependency lookup, open | Prove transitive invalidation including negative dependencies and later-only effects. Compare against cold replay before deleting any producer. |
| 6 | Native graph storage and execution log | Storage primitives, open | QLM owns the [logical contract](execution-history.md). Verify migration, ordered event replay and unknown-feature refusal without a tensor requirement for acquired programs. |
| 7 | Reuse and substitution of computations | Research only | Prove provenance, admission, continuation, edit and rollback equivalence. Keep experimental execution and storage out of production until independently qualified. |

The [implementation inventory](graph-implementations.md) starts after the Walk transfer.
W09 and W08 left 69 implementations. W10 and W15 left 67. L16 left 66. W07 left 65. W02, W04, W05 and W06
left 61. L19, L20, L28 and L29 leave 57. L02, L34 and W12 leave 54.
The 37 historical obligations count behaviors and remain unchanged.

### Dense row ownership

[W07](../../crates/qlm-wgraph/src/dense.rs) uses one [Rows](https://github.com/chrishayuk/knotrail/blob/32e9cc0c66f5e178f0288dcacf815edda4108015/src/rows.rs)
per dense type. Its owner order is first write, including after replacement.
An absent row differs from an all-zero row. Node order for inspection and
operand order for weighted reads remain separate QLM contracts.

Region closure detaches the affected suffix before assigning any new IDs.
This prevents a remapped owner from overwriting a later row. The QLM region
map is already injective. The general `rename_from` uniqueness check raised
cumulative allocation in 48 of 224 controls. Using `pop` and `set` preserves
the prior suffix scratch bound. Each retained row incurs a position probe
inside `set` before insertion. This migration claims no speedup.
Engine owns the suffix adapter until a shared remap accepts proven unique
owners with equal or lower peak and cumulative allocation and preserves
first-write order, refusal and exact value bits.

### Reverse traversal counterexample

QLM merges incoming relationships by insertion ordinal. At [Knotrail df1fde4](https://github.com/chrishayuk/knotrail/blob/df1fde488268f0d7b7658583b0ec1d11528bff48/src/ordered2/view.rs), ordered2 returns consumers by owner and edge ID. Insert four edges to one target with owners 0, 0, 1 and 2. Change only the interleaving to 2, 1, 0, 0, preserving IDs and both edges from owner 0 in their original order. Encoding only the outgoing rows gives the same Knotrail state in both cases. QLM observes different incoming sequences. In a local enumeration, 22 of 24 permutations changed the owner sequence under this projection. The two repeated edges account for the two matching permutations.

A bounded consumer probe added a destination ordinal as a typed edge property. Across all 24 permutations and 16 assignments of two relationship types, all 384 state identities were distinct after reloading the segment. Four type filters per state matched QLM in 1,536 comparisons. The consumer rejected 72 cases with missing, duplicate or out-of-range positions. This test materialises all incoming entries and looks up each owner row. It establishes sufficiency for the fixture only. It does not supply a production index, a migration of old records, or a bound on physical read cost.

Use a stable ordering key independent of the edge ID when testing revision costs. In a synthetic 1,024-edge row, deleting the first incoming edge forced 1,023 property replacements with dense ordinals. Allowing gaps avoided all replacements. With identical edge IDs and parent rows the ordered2 child segment fell from 141,160 bytes to 5,608. First, middle and last deletion at five sizes all reopened with the expected order and the original parent intact. The key still requires an efficient ordered index. The probe sorts a complete row and cannot establish bounded access, concurrent insertion semantics or compaction safety.

A compatible mapping must preserve incoming order independently of outgoing slots. Retyping a relationship must keep its incoming position. Moving it to another destination must append there. Undo must restore the prior position. Check mixed relation types, repeated uses, failed edits, cold reload and resource bounds. Sorting by source or allocating a full incoming row before a bounded read does not establish equivalence.

## Responsibilities and evidence

Engine owns each QLM exception below. These are migration questions for existing code. Availability of the corresponding Knotrail facilities requires separate evidence.

| Existing implementation | Responsibility that stays in QLM | Evidence needed before removing the local structural mechanism |
|---|---|---|
| [Walk](../../crates/qlm-wgraph/src/policies.rs), B3.3 and shared readers | Score and admit evidence, select paths, enforce limits and pool outputs | One ordered expansion for ordinary and prepared rows. Prove repeated uses, through edges, excluded intermediates, cancellation order, arithmetic and retry. Remove the private loop. |
| [Incoming index](https://github.com/chrishayuk/knotrail/blob/32e9cc0c66f5e178f0288dcacf815edda4108015/src/incident.rs), [sequence](../../crates/qlm-wgraph/src/sequence.rs), B5.5–6 | Define sentence scope, order, roles and origin eligibility | Compare both directions to a cold walk after substitution, removal, reorder, undo and storage permutation. A changed order must reach every semantic consumer. |
| [Occurrence relation](../../crates/qlm-wgraph/src/occurrence.rs), [reuse](../../crates/qlm-block/src/occurrence/reuse.rs), B3.1–5 and B5.10 | Define form matching, lexical and structural depths, source competition and output eligibility | A shared occurrence index retains each directed witness. Vary an output-ineligible occurrence and measure effects on eligible outputs. Preserve separately editable equal values and refusal on stale support. |
| [Node storage](../../crates/qlm-wgraph/src/node.rs), [identity](../../crates/qlm-block/src/compose/reconstruct/identity.rs), B5.7 | Map model, token, mention and derivation identities to semantic references | Resolve epoch-stamped uses across renumbering, reject stale derived references, and preserve independently inspectable versions for two deferred consumers. |
| [Mutation journal](../../crates/qlm-wgraph/src/state/journal.rs), [regions](../../crates/qlm-wgraph/src/region.rs), [session log](../../crates/qlm-block/src/compose/session/log.rs), DB-75 | Decide what is valid, pending, retained or committed and what inputs reproduce it | A single structural transaction covers graph and index changes. Test every cancellation and budget cut, including rollback work. QLM must still reconstruct semantic state from observations and logged decisions. |
| [Persistence](../../crates/qlm-format/src/native.rs), [program graph](../../crates/qlm-program/src/graph.rs), B5.9 | Interpret versioned model declarations, acquired programs, numerical contracts and historical provenance | Cold reconstruction preserves identities, ordered dependencies, typed values, source revisions and refusal of unsupported declarations. Physical indexing alone cannot resolve ambiguous legacy semantics. |

These rows overlap. Moving a loop, replacing an allocation or wrapping a second producer does not retire a policy. The 37 historical obligations still include nine necessary operations and 28 shareable or transitional semantics.

## Worked example · B5.6

A relationship edit can invalidate a later query whose own occurrence never moved. The following is a target transaction contract, beyond the ordered visitor under review.

1. Knotrail exposes the old and proposed graph views, affected occurrence and edge identities, directed order and revision lineage. Distinguish a rolled-back branch from a later branch that reuses its local revision number.
2. QLM determines which computations depend on that change. Include absent relationships, eligibility, order, roles and sentence boundaries. A dependency on the absence of a match can change when a new edge arrives. A list of previously selected edges is insufficient.
3. QLM invalidates the transitive consumers before reuse. Recompute affected features from the earliest changed prefix or leave them explicitly unavailable. Include admission at END, pending requests, subsequent addresses and cached predictions. Retain unaffected identities and inspectable historical versions.
4. Publish structural and derived changes together. On cancellation, malformed input or budget exhaustion, leave the prior committed state usable. Account for inspected edges, invalidation, reconstruction, retained values and rollback. If a caller already mutated a graph outside the transaction, refuse stale reads until restoration or reconstruction.
5. Compare with cold execution immediately, after appending a word, at END and into the next sentence. Test an unrelated edit, an inverse, a repeated revision and a delayed-only effect. Check all score bits, structural witnesses and pending work. Matching winners alone cannot validate reuse.

## Current integration scope

[PR #377](https://github.com/chrishayuk/qlm/pull/377) separates row ownership from expansion.
[PR #378](https://github.com/chrishayuk/qlm/pull/378) replaces the private expansion loop with
[Knotrail 0.2.0](https://github.com/chrishayuk/knotrail/commit/7c1eaf7fa4d69e5c1c8a79b1775e2419e9916009).
QLM pins [Knotrail 0.10.1](https://crates.io/crates/knotrail/0.10.1) from crates.io, by exact version and by the
checksum in `Cargo.lock`, with default features disabled. The former pin was 0.8.0 at
`da17de7f90a6431fc90a43d95a83e1405257ef31`. Every module that QLM uses (`linked` with its two halves, `attributes`,
`undo`, `rows`, `chain`, `postings`, `names`, `compact`, `acyclic`, `walk`) has the same source bytes in both, and so
have `identity` and `visit`. Check `cargo tree --locked -e features -i knotrail` and
`cargo tree --locked -e normal -p knotrail` when updating it. No optional feature or additional runtime crate is
enabled. `compute`, `ordered2` and `digest` add `sha2`, and `sqlite` adds `rusqlite`; each needs its own review.

QLM builds and scores the rows and controls exclusion, reuse and path charges.
A refused path can already have required a full scored row. Count construction,
inspected edges, retained values and rollback separately from emitted paths.
Verify ordinary occurrences, prepared slots and any scoped program calls using
the same directed walk. Neither DB-75 nor B5.6 closes with a traversal change.

### Names, attributes and postings

Version 0.6.1 closes the memory findings below that kept W04 and W05 in QLM.
[Postings](https://github.com/chrishayuk/knotrail/blob/2a79f020fad5986bb18e0bfc2fa99625d1c1c878/src/postings.rs) now serves token and typed features,
[Holders](https://github.com/chrishayuk/knotrail/blob/2a79f020fad5986bb18e0bfc2fa99625d1c1c878/src/holders.rs) the exact attributes and
[Names](https://github.com/chrishayuk/knotrail/blob/2a79f020fad5986bb18e0bfc2fa99625d1c1c878/src/names.rs) the feature types.

One probe ran on 971b9946 and on this change. Over 300 random edit histories
every score bit and every lookup count agreed. The table gives the highest live
heap in bytes while the state is built, counting a grown block beside the old one.

| State | 971b9946 | This change |
|---|---:|---:|
| 257 typed values on 83 nodes, written in descending order | 1,705,444 | 1,625,892 |
| 1,000 typed values on 12 nodes | 1,240,148 | 984,916 |
| 512 token values on 45 tokens | 162,480 | 98,032 |
| Three attributes on 2,000 nodes, 2,000 values | 3,034,710 | 2,475,056 |
| 5,000 type names | 760,828 | 500,792 |

No typed fill step had a higher total. A single update can still ask for more
at once than before, when the owners of many values move into a longer list or
a tree. In the first row that was at most 85,448 bytes. Replacing one attribute
on 2,000 nodes with 40 values kept 82,392 bytes where it had kept 78,384.

An undone attribute edit still costs four values of the undo allowance, so no
transaction is admitted or refused differently. One of the four is no longer
stored. The charge can drop to three with a test of admission at the exact limit. Run
`cargo test --locked -p qlm-wgraph --lib state::journal` for the index against a
scan of the nodes and for the name after the last id.

### Sequence groups and contract reachability

QLM retains W12. Guardian measured identical groups but greater peak requested
heap in the Knotrail postings trial at `a8a3e5c5`. For 4,096 repeated eight-symbol
rows, the debug grouping probe went from 66,128 to 205,444 bytes. For 4,096
distinct rows it went from 727,024 to 1,089,544 bytes. These figures exclude graph
construction. Engine owns the retry once both grouping APIs preserve first
appearance, occurrence positions and bitwise keys within the existing memory
envelope, including the returned vectors.

Knotrail [walk](https://github.com/chrishayuk/knotrail/blob/48b4537ee1825a1fa9531697b785ea0726e22099/src/walk.rs) finds the
contracts that the programs of a checkpoint use. Of the modules that QLM uses,
`chain`, `compact`, `incident`, `outgoing` and `postings` changed between 0.7.3
and 0.7.7. QLM needed no change for them. Run `cargo test --locked -p qlm-wgraph --test policies`
and `cargo test --locked -p qlm-block --test execution_contracts`.

### Edges and attributes

[Linked](https://github.com/chrishayuk/knotrail/blob/48b4537ee1825a1fa9531697b785ea0726e22099/src/linked.rs) holds the edges of every node in both directions and
[Attributes](https://github.com/chrishayuk/knotrail/blob/48b4537ee1825a1fa9531697b785ea0726e22099/src/attributes.rs) the exact attributes with the index of who
holds a value. Each write returns a change that the typed journal keeps and gives back
to undo it, and each closes a region with its new ids. QLM decides which writes are
admitted, what they cost and what a proof watches. This retires W16 and the storage of W01.

### Region closure

[Keep](https://github.com/chrishayuk/knotrail/blob/396bcbf9b4aefe7d244bc7ed1194d7a6c6ab9644/src/compact.rs) finds what a kept
node reaches inside a region and gives the kept nodes their new ids. QLM reports
what each node refers to and checks the budgets of the enclosing scope. Edges and
attributes [close themselves](#edges-and-attributes).

`region_closure.rs` compares all 512 graphs of three nodes and all eight choices
of roots with a separate reachability oracle. Every completed commit measured
from 3 to 65,536 nodes had the same or a lower peak. A closure that
the enclosing scope has no room for is refused after one bit for each node of the
region: 8,224 bytes at 65,536 nodes, where a chain of all of them took 1,285,712
before the transfer and a single kept node took 168. `Remap` is deliberately
Knotrail's `Renumbering` under QLM's name. Callers use `get`, `kept` and
`released`.

### Walks

[Walk](https://github.com/chrishayuk/knotrail/blob/230456ddc0c02809c9145e7f70b69c3ad798450a/src/walk.rs) visits what some nodes reach, once each, in one of
three orders. It now serves five QLM traversals: expiry, inverse protection,
commitment, the repoint guard and what a settlement retains. QLM passes the
relations to follow, where to stop and the charge for each step.

The former loops stay as a test oracle in `cycle/selection/lifetime/walk_tests.rs`.
On 4,000 random graphs with cycles and repeated edges, the expiry order, the
commitment writes and the inverse walk agree with them. For the inverse walk that
includes every charge, every visited node and the step at which a budget refuses.

### Qualification at 0.6.0

The cycle adapter supplies the existing node ID as Knotrail’s resident key.
A proposed node has no resident key. The ordinal space, traversal order and
charges are unchanged. At 4,096 nodes both 0.5.4 and 0.6.0 used 4,098 reads
and 846,368 bytes of peak live allocation in the direct scanner fixture.
This measures the scanner alone.

Two isolated trials explain why further responsibilities remain with QLM.

* **W04 and W05**. Token pruning keeps the place of a vacated value. Typed
  replacement releases it. Reintroduction at the wrong place changes the
  floating-point sum. Run the [order control](../../crates/qlm-wgraph/tests/typed_features.rs)
  and [region remapping control](../../crates/qlm-wgraph/tests/region_closure.rs)
  before revisiting this transfer. Boxed per-type Postings matched scores
  but exceeded the allocation baseline. With two typed nodes and thirteen
  feature types, give the first node one key of weight 0.125 per type, then
  do the same for the second. Peak live requested bytes rose from 17,004 to
  17,644. Also test removal in ascending node order after assigning the same
  257 values to 83 nodes in descending order. At nine owners dropping to
  eight the update peak rose from 268,060 to 309,532 bytes.
  Token postings also regressed in 214 of 9,141 measured update peaks.
  For 45 tokens with 512 keys each, insert features in descending node
  order, then prune in ascending order. At node 22 the update peak rose
  from 1,130,858 to 1,216,714 bytes. Compare live
  peaks, retained memory and allocation calls through deletion and reuse.
* **L23**. In an isolated on-demand join of 128 independent operations,
  fail each position and retry the same demand. One worker made exactly the expected
  number of `Operations::run` calls through failure across 256 attempts.
  With two and seven workers the reported node, tick and empty result
  statuses agreed, but cumulative run counts could exceed the serial prefix.
  Even with one worker, failing the first operation gave 128 `cost` calls
  and one `run` call. Verify all callback phases for strict callers.
  Before substitution also compare live wake order, captured evidence,
  first refusal, rollback, physical work and retained results.

### Cycle checks

L16 replaces the [private reverse search](https://github.com/chrishayuk/qlm/blob/6e0d89b22b77716bf50ffb3d495730657609653e/crates/qlm-block/src/cycle/writes/acyclic.rs)
with Knotrail's [cycle check](https://github.com/chrishayuk/knotrail/blob/32e9cc0c66f5e178f0288dcacf815edda4108015/src/acyclic.rs). The [QLM adapter](../../crates/qlm-block/src/cycle/writes/acyclic.rs)
declares which relationships are dependencies and which identity links a
proposal supersedes. A planned node and an existing node with the same
number are distinct. Only existing nodes have incoming rows. Each inspected
position, including a skipped use, must retain its charge. The first failed
visit must stop the search.

For a single immutable preflight, existing nodes keep their indices below
`graph.len()`. New nodes sort after them in declaration order. The caller
validates both indices against vectors before the check. Adding the live
length to a new index preserves the order of `Source` without allocating a
mapping table. This temporary key cannot identify a node after mutation.
Only the write plan can resolve a new reference during application.

Recheck decisions against forward reachability and compare visit order,
read charges, retained values and every cancellation cut with the previous
revision. No scheduler, posting index, storage or model format changes here.
Both qlm-block and qlm-wgraph inherit the exact [workspace pin](../../Cargo.toml).

### Directed chains and typed transactions

The pinned release labels these APIs experimental. Engine owns the adapters
and must repeat qualification at each pin. No optional feature is enabled.

* W10 uses `chain::follow` over a borrowed graph. The token population is
  complete and unique. A sentence uses incoming membership and validates
  each binding. The caller supplies an exact boundary predicate. Node IDs,
  equal word values and edge insertion order cannot determine word order.
  On a fork from 0 to 1 and 2 the fold sees 0 before refusing. Do not publish
  intermediate effects. Preserve the error and visited prefix for a fixed
  graph, including the first malformed membership encountered.
* W15 uses `undo::attempt` for bounded, in-memory typed edits. The guard
  outlives the callback. A returned error or a panic rolls back to the
  graph mark. Callers must propagate refusals. QLM restores output slots,
  destination ranks, types, attributes, validation evidence and revision.
  Reusing a revision number after undo does not identify an abandoned branch.
  Cancellation still comes from QLM. A primitive cannot be interrupted midway.

Run `cargo test --locked -p qlm-wgraph --test outgoing_order` and
`cargo test --locked -p qlm-wgraph --lib state::journal` for permanent guards.
The tests cover repeated uses, a late fork, zero-room edits, a full scratch
reservation, late unwind and exact rollback. Recheck mixed commits and refusals,
the admission panels and frozen receipts against the parent before promotion.
Do not extrapolate to region publication, general dependency scheduling,
historical persistence or reference lifetime.

### W08 live outgoing index

Each source stores its edges once in [Outgoing](https://github.com/chrishayuk/knotrail/blob/32e9cc0c66f5e178f0288dcacf815edda4108015/src/outgoing.rs).
This replaces the [separate QLM slot vector](https://github.com/chrishayuk/qlm/blob/fecc649bce6ca0378d833c0a1fe188cc1eb5d545/crates/qlm-wgraph/src/node.rs)
and its insertion, reindexing and undo code. QLM provides the relationship type.
A typed lookup preserves duplicates and supports either end. A metered visit
starts at the physical slot and reports misses so the consumer can charge
and stop at the original boundary. Filters never define token sequence order.

QLM still validates roles and versions, reserves undo space and restores the
independent incoming ranks. Knotrail restores the outgoing slots of removed
edges interleaved with survivors. Removing and restoring a group can still
rebuild an index. This migration makes no constant-time rollback claim.

Run `cargo test --locked -p qlm-wgraph --test outgoing_order --test incoming_order`.
The [sequence control](../../crates/qlm-wgraph/tests/outgoing_order.rs) uses equal
tokens in a different directed order. Duplicating membership or a successor
must cause refusal. Aborting must restore ordered reads in both directions.
Removing a necessary successor must break the chain until restored.

### W09 live incoming index

Each destination owns one [Incoming](https://github.com/chrishayuk/knotrail/blob/32e9cc0c66f5e178f0288dcacf815edda4108015/src/incident.rs)
row. QLM keeps its typed node and relation IDs and calls the same Graph methods.
No checkpoint or API conversion is required. The [incoming order tests](../../crates/qlm-wgraph/tests/incoming_order.rs)
exercise interleaving, duplicate uses, failed transactions and closure. The
[deferred consumer test](../../crates/qlm-block/src/slots/deferred/tests/coverage.rs)
checks predecessor identity, cancellation and exact limits across 120 arrival orders.

| Order | Authority and reconstruction |
|---|---|
| Physical layout | Knotrail may group by relation. Preserve rank across groups, including filtered misses that consume visits. |
| Arrival | Append per destination. Retype at the same rank, redirect at the new tail and undo in reverse journal order. Preserve repeated equal uses. |
| Observation | QLM follows graph sequence links and records origin and demand. Allocation order alone cannot recover these. |
| Execution | QLM keeps its scheduling, first refusal and publication rules. [Region closure](../../crates/qlm-wgraph/tests/region.rs) removes region uses and reinserts survivors by source and outgoing slot. Replay that transition even if IDs stay fixed. |
| Numerical reduction | Preserve term order and decoding method. Delta decoding and full decoding have separate rounding paths under the existing [intervention tests](../../crates/qlm-block/tests/contracts.rs). |

Two graphs can compare equal under `first_difference` with different incoming
orders. Verify reverse visits and their costs directly. Requiring original
arrival order across region closure would change existing peer selection.
Keep any such change separate. Interior removal and restoration still shift
ranks. Repeated front removals can be quadratic. Journal limits bound undo
values and do not measure these physical shifts. DB-75 remains open.

## Which debt can Knotrail help retire?

| Historical category | Structural opportunity | What QLM must still demonstrate |
|---|---|---|
| Decisions (12) | A common read can supply candidates to B1.5, B1.8 and B1.12. | The model determines addresses, competition and eligibility. Moving a read cannot retire its decision. |
| Mixtures (8) | An ordered visit can supply B2.5–8 with the same evidence and witnesses. | Preserve normalisation, mass constraints, numerical reduction order and influence from disallowed outputs. |
| Copy and reuse (5) | B3.3 uses shared expansion. B3.1, B3.2, B3.4 and B3.5 could share indexes and directed uses. | The five readers have different provenance, scope, matching and membership requirements. Test each after edits. |
| Fitting (5) | A shared graph can supply the same evidence during fitting and inference. | No optimiser or objective is replaced by traversal. Preserve lifecycle, cancellation and reproducible fits. |
| Transitional (7) | B5.5 and B5.6 can share order and incidence indexes. B5.7 needs versioned uses. B5.10 can use common relations. | QLM must still resolve B5.1 feature authority, B5.3 mention state and B5.9 provenance. Historical references and interpretation remain semantic obligations. |

The first removal is one private path expansion loop. B3.3 is a necessary operation.
The 37 historical entries include nine necessary operations and 28 shareable or
transitional semantics. Independent review against each original exit test governs
any future change to those counts.

### Construction at type capacity

Caller-supplied operations use checked construction. Each query, key, output and
backward name consumes an id only on first use. A failed construction discards
its private namespace. Lift counting resolves both additional names before
starting any worker. The two-name lookup on an existing graph admits both or
neither. Reusing known names is legal at capacity. Python reports the graph's
type-name budget refusal. Rust callers with dynamic declarations use
`Program::try_new`, `Graph::try_new` and `try_count_lift`. The infallible APIs
remain for trusted static declarations.

Python quantity, effect and cycle declarations use the existing typed journal.
This includes the optional goal name. A graph supplied by a caller may have
only one free id even when every name in the next declaration is built in.
