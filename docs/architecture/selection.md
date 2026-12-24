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

## Counted weights and the slot decision

B1.2 remains open in the [decision inventory](remediation-322.md#b1-decision-policies).
The question is how much weight to give a read given an address. The
composition resolves that address from the current graph. A compiled
table is a projection of immutable model data and holds no document
state, witnesses, predictions or clocks. It is shared across sessions.
No program or acquisition rule changes.

`select::Observation` accepts a total, hits and an optional fitted
probability. `Rates::compile` resolves an explicit fit, including zero,
or the smoothed rate in the original operation order. It stores one
weight per key and the unseen prior. Counted gates and slot reads
both search the same fixed-width representation. Signed context
tokens keep their full width and leading -1. A packed prefix remains
an unsigned 64-bit address, with an unknown prefix distinct from
a known padding symbol. A numeric fine row still shrinks toward
that primary weight. Even a missing fine row executes the final
multiply and divide because omitting them can change the last bit.

The slot step used to consult three maps to decide each read. Its
only gate input during prediction is now one compiled weight. The
class distribution, condition fallback, continuation and graph scope
are separate and unchanged. The raw checkpoint inspection method
`ReadTables::lam` evaluates one observation for diagnostics. There is
no public `ReadTables::mix` path to run a prediction from caller values.
The test reference computes the historical arithmetic independently.
Checkpoint hash inputs still include the original three sparse columns
in their original order. A different model builds a new index.

### Costs and limits

The index owns two flat arrays. For N distinct addresses of width W
the payload is 8 × N × (W + 1) bytes. Compile time includes sorting
the addresses and temporary row storage. Lookup compares at most W
components per binary search probe. Counted prefixes replace their
old 16 bytes per key with the same 16 bytes. The slot index adds to
the retained checkpoint columns. The following payloads exclude
allocator overhead, headers and compilation scratch.

| Fixture | Distinct keys | Width | Additional payload |
|---|---:|---:|---:|
| NR7, EM and composed sections, each | 154,931 | 2 | 3,718,344 bytes |
| Consume | 151,149 | 2 | 3,627,576 bytes |

Engine owns this duplication until the section reader can retain one
lossless representation that reproduces the count columns, fitted
columns, step identities and model bytes. An execution retirement
does not pay down this storage cost.

### Other decisions still in the inventory

Copy and exact reads now evaluate one logistic formula with model
coefficients. Copy retains standardisation, logit clipping and a
strict threshold. The numeric gate includes equality. Copy and
numeric reads use the same ordered accumulator for equal outcomes.
Only the numeric read sorts the pooled output by ID. Copy settlement
uses the gate and the existing occurrence witness without projecting
a second proposal. These changes remove repeated work. All eight
mixture policies and five copy or reuse mechanisms remain counted.

[Independent review](https://github.com/chrishayuk/qlm/pull/341#issuecomment-8015117019)
keeps all 13 decisions. Only the slot columns can supply a fitted
override. Resolving it at construction still leaves that policy in place.
DB-76 records the duplicate index and exit test. Preserve sparse support,
missing prefixes, overflow, round-trip, re-pointed identities, threshold
equality, calibrated outcomes and replay during migration.

## Declared debt

- The per-family parts above, still code (parity).
- Dead parameters kept for identity, hashed and never deciding: the counted gate section's `min_lam` and
  `AddressEstimator::min_lam` (removed by a section format version with an identity migration).
- The numeric read's derivation distribution (a softmax of the policy's scores) is a selection decision outside this
  contract; it moves into the shared scorer (S2.2e).
- The read phase's own rows, mentions and candidate edges are written outside the write list (see
  `ComposedSession::last_writes`); routing them through it is a dated follow-up.
