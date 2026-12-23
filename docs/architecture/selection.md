# Selection

The composed reads submit ordered terms to `Selection::apply_ordered`.
The public probability interface is `Selection::apply`. The Rust syntax
check requires exactly one probability application in `Selection::apply_recorded`.
It checks the full call and recording hook. Only the explicit log modes are
excluded. A variable mode, a qualified call or an indirect reference to the
method fails the check. The fixture `a_second_probability_mixture_fails_the_contract`
covers duplication, disappearance and replacement. Calls to the retired
helper remain forbidden. The historical site register accepts removals only.

## The contract

- **Admission** uses the declared sense (`Above`, `AtLeast`, `Always`),
  a finite gate and the proposal’s empty policy.
- **Application** uses the declared scale, floor and reduction. Probability
  mixtures retain linear mass arithmetic. Exact memory, masks, selected
  additive contributions and evidence apply log scores. Evidence preserves
  running log-add order. These policies still need separate parity checks.
- **Posterior** uses the admitted proposal’s contribution to the observed token.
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
