# Effects: how executed capabilities change working-graph state (design, target)

Status: **target**. This is a design for review; nothing here is implemented yet. It answers the open item "semantic
effects over the working graph" in [status.md](status.md), and gives collection and event state a common base.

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

1. **Port `apply_effect`** onto the contract.
   - Parity: SEM-001's recorded transitions give identical after-states and answers.
   - Undefined cases refuse identically.
2. **Port `acquire_effect`** as a synth stage.
   - Parity: the same hypotheses, in the same Occam order, on the SEM-001 packs.
3. **Write the states.** Then move sem009 and sem011 to read their states from the graph.
4. **Collections** follow as the first new use. They are an intentional change, evaluated separately.

## Open questions

- **Versioning and budgets.** Keep all versions (simplest, fully addressable) or only the latest per entity, with
  older versions released when a region closes? This has budget consequences in long documents.
- **Role binding.** The candidates come from the sentence's entities. Should the role-to-entity assignment that
  `acquire_effect` searches become a weighted selection learned from data (allowed: statistical selection), or stay
  exact enumeration under a bound?
- **Crate placement.** Should `apply` live in `qlm-block`, which knows about sentences and spans, or in `qlm-wgraph`
  plus `qlm-program`, keeping language out of it? The trigger edge is the only language-specific part.
