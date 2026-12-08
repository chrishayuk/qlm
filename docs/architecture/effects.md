# Effects: how executed capabilities change working-graph state (design; steps 1 and 2 implemented)

Status: **step 1 (apply) ported with parity (2026-12-08); step 2 (acquisition) ported with parity (2026-12-08)**;
direction approved 2026-12-08. Implemented:
`qlm_program::effect` (the contract, content identity, JSON) and `qlm_block::effects` (application on the working
graph), qualified against MID-SEM-001's `apply_effect` (440/440 cases, `crates/qlm-block/tests/effects_parity.rs`);
`qlm_synth::effect` (acquisition from examples), qualified against `acquire_effect` (11/11 effects, 550/550
orientations, `crates/qlm-synth/tests/effect_acquire_parity.rs`). Role binding, writing the states from sentences
(step 3), collections and the trigger span are still target. It answers the open item "semantic
effects over the working graph" in [status.md](status.md), and gives collection and event state a common base. The
decisions below settle the earlier open questions.

## The gap

A capability today returns a value:
- `Invocable::apply(args) -> Option<Value>`;
- `qlm_program::exec::run` returns values and a report.

The caller then writes the value as a Result node (`qlm_block::invoke`). Nothing lets an executed capability *change
the state it reads*, for example:
- "Tom gave Ann 3 apples" changes two counts;
- "Ann lost her hat" makes a fact unknown.

The research layer does this privately: `mid/sem001.py` `acquire_effect` / `apply_effect` work over a dict of counts
per entity, with each role assigned KEEP, UNKNOWN or an acquired term over `{n, x, y}`. Without an engine contract,
each new semantic mechanism would grow another private executor.

## Principle: an effect is an event, not an overwrite

Applying an effect **writes new state; it never edits old state in place**.

1. **Create an Event node** (`NodeKind::Event`).
   - Provenance: the capability's `ModelRef` (content id) and its execution mode, from the one vocabulary in
     `qlm_block::labelled::provenance`.
   - A `from` edge to the sentence or token span that triggered it, so it can be addressed from language.
2. **Bind each role.** For each role (agent, recipient, theme), add an edge `role:<name>` from the Event to the bound
   entity node. Binding uses the common `Address` contract, the same one capability arguments use, with no special
   binder.
3. **Write each role's update** as a new state node: a Quantity, or a Fact, or a Collection membership.
   - The new node has an `after` edge from the Event and a `version_of` edge to the state it supersedes.
   - The superseded node stays, so earlier states remain addressable. "How many did Tom have before?" is then a
     read, not a recomputation.
4. **Updates are programs.** An update is one of:
   - `Keep`: no node is written;
   - `Unknown`: a state node with no value, marked unknown;
   - `Set(program)`: a `qlm_program` graph over the bound roles' current values and the event's operands, executed by
     `qlm_program::exec` under the caller's budgets and the capability's declared domain.
5. **Queries are read-only effects.** A query writes a Result node with a `derived_from` edge to every state it read,
   exactly as computed results are written today.

## Atomicity and exploring hypotheses: regions

An effect is applied inside a **region** ([state.md](state.md), "Regions"):
- **Undefined or out of domain** (a count would go negative; a value it reads is unknown): discard the region. Nothing
  is written, and the refusal is counted in the execution-mode account.
- **Competing bindings or competing effects** (which person is the agent; whether "gave" is a transfer or a loss):
  each hypothesis gets its own region. Selection then commits one of them. That selection is ordinary weighted
  selection, with no gold answers at inference.
- **The write rule makes this sound.** A region can only write its own nodes, so an effect cannot modify existing
  state. It must add versions, which is the event principle above.

## Collection and event state

Collection and event state are built on this contract.
- **Collections:** a `Collection` node, plus `member` edges written by effects (`Set` over membership), versioned like
  counts. Counting a collection is a read over its current members.
- **Event sequences:** Events are ordered by their trigger span. "What happened after X" is addressing over Event
  nodes (lift, exact or dense features), with no separate timeline store.
- **Dense features (requirement 6)** may be written on Event and state nodes like any other node. A sentence's
  contextual vector on its Event lets statistical reads address what happened, beside exact reads of the resulting
  state.

## Contract sketch

```text
qlm_program::effect
  Effect { roles: Vec<Role>, updates: Vec<Update>, query: Option<ProgramGraph> }   // content-addressed with the library
  Update = Keep | Unknown | Set(ProgramGraph)                                       // a program over role values + operands
qlm_block::effects (or qlm_wgraph, if it stays free of block concerns)
  apply(g, effect, bindings: &[NodeId], operands, budgets) -> Result<EventId, Refusal>   // inside a region; commit or discard
```

An effect is a capability whose output is a **graph update** instead of a value. It is stored, identified, merged,
verified and labelled by the existing machinery. Acquisition (`acquire_effect`'s search: the smallest consistent
hypothesis per role) becomes a stage of `qlm_synth`. It reuses term search, because each `Set` is a term.

## Migration and qualification

1. **Port `apply_effect`** onto the contract. **Done (step 1).**
   - Parity: the 11 effects SEM-001 acquires from its training packs (learners A, B, C, seed 0, n = 50), 440 seeded
     cases: 194 updates, 55 answers and 191 undefined cases all match. The compiled programs equal the term stage's
     lowering (`qlm_synth::term::lower`).
   - Undefined cases refuse identically, and a refusal leaves the graph unchanged.
   - As built:
     - `Effect { arity, updates: Keep | Unknown | Set(Operation), query }`. A `Set` or query program takes
       `(n, role 0, role 1, ...)` and has one result. `Term::compile` lowers an ADD/SUB tree in the term stage's
       layout, and `qlm_program::exec` runs it under the caller's ALU, store and aggregate-work bounds.
       `Effect::evaluate` reads one snapshot. A value-less role enters as an ALU unknown, so a program that reads it
       is refused and one that does not read it is unaffected. Domain: whole-number counts, never negative.
     - Identity is the SHA-256 of `qlm-program/effect/1 counts`, the arity, the update tags and the programs'
       capability ids. The programs are stored as capabilities, and the effect's JSON refers to them by id.
     - State representation: an entity's state is a chain of Quantity **state nodes**, each with a `state_of` edge
       to the entity, a `value` (or an `unknown` mark), and `version_of` to the node it supersedes. The current
       state is the one no other state node of the entity supersedes. A state node marked `rejected` (the cycle's
       goal test rejected the step that wrote it) is not part of the chain: never current, superseding nothing.
       Two current states, or state nodes with none current, are refused as malformed. `current_state` returns Absent / Unknown / Value. Only `Acquired`
       and `Supplied` label an effect, and `apply` checks that the id is the effect's content id. A negated state would be a further mark beside `unknown` (hook only).
     - `qlm_block::effects::apply` works in a region. For an update, it writes an Event node with provenance
       (effect id and mode), a `number` attribute and `role:<i>` edges, plus one state node per non-Keep role (an
       `after` edge from the Event, and `version_of`). For a query, it writes a Result node with `derived_from`
       edges to the read states. Then it commits, or it discards and refuses. Caller bounds: region budgets,
       `max_versions` per entity, ALU, store bits and work.
2. **Port `acquire_effect`** as a synth stage. **Done (step 2).**
   - Parity: the 50 training examples per operation that `acquire_effect` receives (the same learners, seed and
     packs as step 1), stripped of all text: every one of the 11 effects, all 550 per-example orientations (134 bind
     the participants in the other order) and the counts fitted match; each effect's id equals the step-1 fixture's.
     The generator re-ran the reference on the stripped examples and got the same results.
   - As built (`qlm_synth::effect`):
     - Examples are transitions: the event's number (or none), each participant's state before (count, unknown,
       absent) in order of mention, then the states after or an answer. The arity is the most frequent participant
       count (ties: the smallest); other examples are not fitted.
     - Hypotheses per role: `Keep`, `Unknown`, then terms (`qlm_program::effect::Term`, compiled to the term
       stage's lowering). Their order is a documented enumeration **policy** (`effect::order`): linear terms by
       size; within a size, by operator, then the smaller term on the left before on the right, then the leaf;
       leaves are `n` then the roles. The term stage's own enumerator is not used, because it keeps one term per
       tuple of values and orders by its arena, while which of two equivalent terms is chosen (`n + x` or
       `x + n`) decides the effect's identity.
     - Search: combinations by total size, then lexicographically by index; all-`Keep` skipped; the first one
       consistent with every example under some orientation (participants to roles, permutations in
       lexicographic order); each example's orientation is the first that fits. Queries: the first consistent term.
     - Consistency is decided by executing each candidate through `Effect::evaluate_on` (a refusal never fits;
       an event without a number refuses programs that read `n`), and the chosen effect is executed whole on every
       fitted example before it is returned.
     - Bounds are the caller's: largest term, terms per role, orientations, each program's step allowance, store,
       ALU, and one account (`Meter`: one expansion per combination tested, every step). A spent account or a
       cancellation is a status; no consistent hypothesis is `Exhausted`. Deterministic.
     - JSON: a `run_request` with an `effect` field (`qlm_synth::effect::json`). A bare-input term (`n`, or a
       role) compiles to one register copy, written in the capability JSON as node op `COPY` (a = b = the source,
       like `LOAD`); before 2026-12-08 such an effect (SEM-001's `own`) had no JSON form.
   - **Python** (`qlm.capabilities`, 2026-12-08): `Effect` (`from_terms`, `from_json`, `to_json`, `id`, `arity`,
     `kind`, `evaluate`), `observe(graph, entity, value | None, *, mode, op, max_versions)`,
     `current_state(graph, entity) -> EntityState` (`kind` absent / unknown / value, `value`),
     `versions(graph, entity)`, `apply_effect(graph, effect, bindings, n, *, mode, region_nodes, region_edges,
     max_versions, result_bits, work_bits, store_bits, work)` (`{"event", "states"}` or `{"result", "value"}`, or
     `EffectRefusal` with `kind` / `role` / `read` and the graph unchanged) and `acquire_effect(examples, *, plan
     and budgets)` (the `run_request` path; `effect` an `Effect`). Every bound is an argument. Qualified by
     `python/tests/test_effects.py`: all 440 apply cases and all 11 acquisitions (terms, 550 orientations,
     counts, ids) of the two parity fixtures, through Python.
3. **Write the states.** Then move sem009 and sem011 to read their states from the graph.
4. **Collections** follow as the first new use. They are an intentional change, evaluated separately.

## Decisions (2026-12-08)

1. **Effects are capabilities.** They are acquired from examples, content-addressed and executable. They are never
   hard-coded linguistic rules.
2. **Versioned state and Event nodes.** An event adds versions; it never overwrites.
3. **One pre-event snapshot.** Every update of an event reads the state as it was before the event, and the event's
   writes commit together, atomically, inside one region. The order in which a multi-role event's updates run can
   never change its result: "Tom gives Ann 3" reads Tom's and Ann's counts first, then writes both new counts.
4. **History within explicit budgets.** Versions are kept, and their number per entity and per document is a
   caller-supplied budget. Exceeding it is a refusal, never silent pruning.
5. **Unknown, absent and false are different states:**
   - *absent*: no state node, nothing was ever said;
   - *unknown*: a state node with no value, the information was destroyed or never given ("Ann lost some apples");
   - *false*: an explicit negative value or negated fact ("Ann has no apples", "Tom is not at home").

   Reads and queries report which of the three they met. An answer never treats unknown or absent as zero or false.
6. **Role binding is learned weighted selection** over bounded candidate bindings. The candidates are the sentence's
   entities under a caller-stated bound. Weights are statistical (allowed learning) and never use gold answers at
   inference.
7. **Competing hypotheses are kept where useful.** Each lives in its own region until evidence selects one. Committing
   at once is the default only when one binding dominates.
8. **No new executor.** Effects reuse the exact executor (`qlm_program::exec`, with execution modes) and the
   acquisition machinery (`qlm_synth`'s term search; effect acquisition becomes a stage).
9. **Placement:**
   - effect definitions, with their content identity and serialisation, go in `qlm-program`;
   - graph application goes in `qlm-block` at first, since it binds roles from sentences;
   - it can move down to `qlm-wgraph` once the trigger is the only language-specific part.
10. **Order of work.** Port SEM-001 with parity (`apply_effect`, then `acquire_effect`) before any new semantic
    behaviour.

## Resolved questions

The earlier open questions (versioning budgets, role binding, crate placement) are settled by decisions 4, 6 and 9.

## Under the cycle

`effects::apply_versions` is `apply` at caller-given state versions (one per role) instead of the current ones, with
the event's number optional. The cycle's effect transform ([cycle.md](cycle.md)) uses it so each derivation reads and
extends its own version of an entity's state, and records which version it read in its template. `apply` is
`apply_versions` at the current versions; its behaviour is unchanged.
`apply_versions_counted` also reports the steps the programs used when the application is refused, so the cycle
charges refused work. A state version is not a problem quantity: `effects::is_state_node` (a `state_of` edge) is
excluded from `invoke::operands`, `invoke::state_features` and `CapabilityAddress::score_graph`.
