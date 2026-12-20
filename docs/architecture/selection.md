# Selection

**One selection contract** decides, for every read of a composed session, whether it opens, how its proposal mixes
into the distribution, and what is committed or expires. Code: `qlm_block::cycle::selection` (S2.2, 17 Dec 2026).
Every read decision outside that module is a call into it (the copy read, the value and Boolean reads, the reads
after an answer and inside a spelled value, the slot reads); `this_is_the_only_mixture_call_site` enforces the one
mixture.

## The contract

- **Open test** (`Selection::opens`): a family's declared sense (`Above`, `AtLeast`, `Always`) over its gate weight. A
  non-finite gate is refused, typed.
- **Proposal and mixture** (`Selection::applies`, `posterior`): the proposal's weight by its declared `Scale` form, a
  floor (`None`, `Add`, `Max`), an `Empty` policy. The reads' mixture is linear in probability
  (`mix::linear_in_probability`), called only from `Selection::apply` (pinned by a test).
- **Not through this contract:** the exact-context memory mixes log-linearly into the base row
  (`mix::log_linear`, `exact::operator`), a distribution step of the chain with its own fitted weight, not a read's
  open test and mixture. Bringing it under one weighted selection is T5's destination (with S2.2e's shared scorer).
- **Commit** (`selection::commit`): the choice (the `asked` edge and the commit marks) is ONE write list through
  `cycle::apply_writes`, recorded (`ComposedSession::last_read_writes`).
- **Expiry** (`selection::expire`, from the read's settlement): close the holder's link to this Goal.
  A repeated closure is a no-op. Other Goals on the same holder keep their links and weights.
  Release the Goal's unasked candidates after its last holder on that relation closes. A Result can
  expire only after every Goal using it directly or through a dependent Result releases it.
  Commitment protects the entire dependency chain. Plan and apply one expiry at a time.
  The ordinary numeric reader still offers a single Goal per token and commits before observation.
  This rule protects shared occurrences when present. It does not create new alternatives.

## Policy is data, not a branch

Unification does not mean uniformity ([principles.md](principles.md)): families keep different senses, floors and scale
forms, as declared data, never as a branch on the family. Today only some VALUES are model data; the parts kept in
code for bit-identical parity with the delivered models are listed by family at the top of
`cycle/selection.rs`, each with its migration (fields of the family's checkpoint section, T8) and deletion condition.

## Declared debt

- The per-family parts above, still code (parity).
- Dead parameters kept for identity, hashed and never deciding: the counted gate section's `min_lam` and
  `AddressEstimator::min_lam` (removed by a section format version with an identity migration).
- The numeric read's derivation distribution (a softmax of the policy's scores) is a selection decision outside this
  contract; it moves into the shared scorer (S2.2e).
- The read phase's own rows, mentions and candidate edges are written outside the write list (see
  `ComposedSession::last_writes`); routing them through it is a dated follow-up.
