# REL-001 • What survives a read?

Relationship Research · 22 December 2026 · engine main `42a37bc8` · [Preregistration](protocol.md)

**The smallest missing demonstration is a second reader using the first reader's choice.**
Make two observations look identical, let a capability choose one, then supply different
consequences for each. Exchange the consequences without changing the observations.
The later read must follow the chosen occurrence. Inspect the actual operand even when
the answers coincide. Correct spelling alone cannot distinguish a reference from a fresh lookup.

## Evidence restored after review

The initial documentation draft omitted the [D4 timing results](d1-d2.md#historical-d4-timing-controls),
[reference inventory](primitive-inventory.md) and [selection controls](address-001-open.md#historical-negative-controls)
when separating the contracts from local research files. These findings still
apply to their original revisions. Later verification is identified separately.

## Reading order

1. [Reference continuity](reference-contract.md) defines the dependency and correction tests.
2. [Open handoff](address-001-open.md) specifies the crossed cases.
   [Evidence gates](gates.md) distinguish execution, acquisition and transfer.
3. [D1 and D2](d1-d2.md) explain what can already be reused and what must wait.
4. [Bounded selection](selection.md) separates score invariance, selection invariance and sensitivity to relationships.
5. [REL protocol v1](protocol.md) and [amendment 01](amendment-01.md) specify
   prospective composition tests. The amendment expands the three-holder panel
   and takes precedence over v1. Neither document authorises a run.

This is a research contract. The architecture and its decision rules remain
in [the engine specification](../../architecture/README.md). All empirical
examples here are development material. Keep them outside training, tuning
and sealed evaluation.

## Inventory at the pinned revision

Paths below are relative to [qlm-block/src](../../../crates/qlm-block/src/) unless specified.
“Available” means the machinery exists. A controlled consumer test is narrower than
learned use from ordinary text. Model sections and fitted data determine which reads run.

| Relationship or operation | What survives and where | Evidence boundary |
|---|---|---|
| Sequence and position | [Token sequence](https://github.com/chrishayuk/qlm/blob/4e8b2ec7/crates/qlm-wgraph/src/sequence.rs), token_graph and clause_read/edit_tests.rs distinguish directed order from node allocation. clause_read/evidence.rs includes distance, first, latest and overlap. | A broken chain can refuse a read. Removing four position features leaves order in the writer and SharedLatest. It cannot establish independence from position. |
| Expression and recurrence | lexical.rs links individual Tokens to shared forms. occurrence/mod.rs records query, source, destination, activation, veto and mass per witness. [Occurrence acquisition](../../architecture/occurrence-acquisition.md) searches bounded forward offsets and conditions. | Learned reuse of a spelling or offset can affect next-word evidence. Neither identifies an entity. The separate [source probe](../../architecture/source-occurrences.md) only tests reconstruction. |
| Containment and selection | clause_read/write.rs and selected_read.rs let a second read follow weighted selection then membership. Relation names are model data. | A clause score is shared by its eligible words. A word counts once per clause and is excluded across competing clauses. No within-clause choice follows from a surviving Token. This read is experimental. |
| Reference and uncertainty | cycle/identity.rs supports weighted candidates, evidence reasons, pending roles and dependency checks. slots and [slot identity test](../../../crates/qlm-block/tests/slot_identity.rs) can follow a binding before projection. | Repointing can invalidate a pinned consumer. Controlled bindings do not establish acquisition of semantic identity from text. Several candidates can stay live. |
| Quantity and role | quantity/holders_tests.rs exercises holder resolution through Tokens. invoke/bind.rs scores operand slots with smoothed counts. [Quantity tests](../../../crates/qlm-block/tests/quantity_graph.rs) exercise consumption of an earlier Result and separate expression from commitment. | A computed Result can be reused. This leaves open whether a capability can pass an unmaterialised choice to another learned capability. |
| Replacement and history | slots/versions.rs and effects/state.rs support supersession and version traversal, with absent, unknown and valued states. | Explicit state operations do not establish ordinary language acquisition of event time, negation or transfer. Verify that the older version remains readable and the stale dependency cannot support a current conclusion. |
| Statistical reads and output | [Address](https://github.com/chrishayuk/qlm/blob/4e8b2ec7/crates/qlm-wgraph/src/address.rs) returns scored node IDs. graph_reads tests compare graph and array reads. selected_read/contribution.rs accepts already reduced outcome evidence. | Equal prediction bits establish parity on tested routes. A node score alone omits the route, role and version. A decoder row cannot certify which relationship a consumer used. |

## Minimal basis to try before extending Engine

1. **Refer.** A query yields weighted witnesses. Each must resolve in the shared graph
   to a particular occurrence via a directed relationship, including operand role,
   scope, version, eligibility and provenance. Keep the query and supporting path
   distinguishable even if endpoints match. Node IDs are graph-local.
2. **Follow or read.** Another operation can use the selected occurrence as its next
   query without accessing a value. Read a typed payload only when the operation needs
   it. Record whether the consumer needs a snapshot, the captured object's current
   property, or a specified historical version. Never silently rebind to a new owner.
3. **Write and revisit.** Write a derived occurrence with ordered dependencies.
   Share equivalent execution, preserve distinct supports, count a duplicate path once
   and keep incompatible alternatives separate. Missing support can suspend work with
   an explicit wake condition. Exhaustion leaves search incomplete.

For example, an entity can participate in a possession relationship witnessed by
an observation. The address picks that observation. Its value may be 3 and its
expression “three”. Another observation can share both. A transfer of 2 and the
recipient's resulting 2 must likewise remain independently editable. Deriving a
recipient total requires a known starting amount or explicit initialisation evidence.
An orange count says nothing about an opening apple balance.

These are proposed behaviours of existing contracts. No new edge vocabulary, store
or address type is prescribed. Address gathers eligible witnesses, Extend allocates
work, Select pools predictions, Commit records justified bindings and Retain preserves
future options independently. To demonstrate a relationship **itself** as an operand,
hold both endpoints fixed and change only the selected role or version (REL-011).
