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

### Resolved weights in the model

The old learned section retained three maps and a fourth lookup table.
It also asked whether an explicit fit existed at every model construction.
The replacement stores one resolved weight at each distinct context.
The class and continuation counts keep their original keys. The unseen
weight still follows the section prior. No private document state,
extra choice of program or new learning method is involved.

The executable read takes `ResolvedRead`, shared between the section and
operator. Its input to the shared lookup is a context from the graph.
The resolved format requires a strictly increasing key sequence and
one weight for each row. It has no lookup by source kind. Source bits
mark whether total, hits and fit were present. A clear count bit requires
positive zero in the corresponding storage cell. A fitted zero keeps its
sign and differs from an absent fit. Unfitted weights must match the
shared count arithmetic bit for bit. A conflicting declaration,
duplicate, reordered key or out-of-range fit is refused. Consumption
never corrects the file by replacing a stored weight.

The source data still matters for identity and inspection. It records
the original observations on the same index. A fitted value is the row
weight itself. The operator hashes its three original sparse streams in
key order. Removing a masked count changes its identity, even if the
active weight stays constant. Five operator IDs from the release build
of `5cd4f92d` pin the original identity contract.

### Migration and costs

Old files with `read.kind = learned` are imported as observations.
They still need the historical fitted-or-smoothed conversion. New files
use `read.kind = resolved`. The outer slot version stays at 1 and older
readers explicitly reject the new kind. Keep legacy files for old
binaries. Rewriting a section changes its bytes and checkpoint digest.
The boost layout does not change.

Rust builders put sparse inputs in `ReadTables.gate` of type
`qlm_block::slots::Columns`. Call `tables.resolve()?` before passing the
result in an Arc to SlotData, SlotStep or SlotRead. The conversion
validates and consumes the editable input. Use `observations()` for a
fresh editable copy. Python's public constructor and inspection contract
are unchanged. Python authoring can hold editable inputs alongside the
model, but an executable slot step retains no input maps.

At address width W the shared key and weight take 8 × (W + 1) bytes.
The two source counts and bits take another 17 bytes on disk and 24
in this build's aligned Rust structure. Lookup remains binary search.
The table below counts only entry payloads for the two historical
width-two fixtures. It excludes allocator costs, headers, map overhead
and temporary storage. This saves resident payload at the cost of larger
serialized sections. These are layout calculations, not RSS measurements.

| Fixture | Addresses | Old resident | New resident | Old disk | New disk |
|---|---:|---:|---:|---:|---:|
| EM | 154,931 | 8,731,968 | 7,436,688 | 5,013,624 | 6,352,171 |
| Consume | 151,149 | 7,610,424 | 7,255,152 | 3,982,848 | 6,197,109 |

Engine proposes B1.2 and the duplicate slot index for independent review.
The proposed boundary is executable selection. Historical conversion,
editable observation inspection, class fallback, post-read evidence and
all eight mixture policies remain. No count changes before review.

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
kept all 13 decisions at the reviewed head. Only the slot columns could supply a fitted
override. Construction-time resolution alone left that policy in place.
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

## Counted capability selection and binding

The graph capability address, invocation keys and operand binding now use
one multinomial count update and one posterior calculation in
[`select::FeatureCounts`](../../crates/qlm-block/src/select/features.rs).
The class can be an offered capability ID, a dense class index or a slot.
One record increments its class prior once. Every repeated feature contributes
in order. A feature absent from the training vocabulary contributes nothing.
An unseen class still gets the smoothing mass. A duplicated offer competes
twice and retains its place in the caller's result.

The working graph, feature extractors, family checks and program executor
are unchanged. This is addressing by statistical counts. It adds no new
learning rule, session state, capability dispatch or graph write. The sparse
table keeps its integral counts and canonical checkpoint form. Dense rows
keep floating-point increments. Feature names are now indexed by an ordered
map for both representations. The dense feature index previously used a
hash map. The sparse reader trades repeated feature lookups for repeated
class-total lookups. Measure both costs before making performance claims.

The full class prior divides by its smoothed total before taking logs.
An offered subset takes logs of the smoothed counts directly. The common
constant cancels mathematically. On the parent `afd6c836` on Apple
Silicon, 204 of 400 paired scores differed at binary64 precision. The
[regression test](../../crates/qlm-block/tests/feature_counts.rs) scans the
original records to check both conventions bit for bit, including reordered
offers, missing classes and repeated observations. An empty list of offers
produces no scores. An entirely masked subset and an overflowing full
prior retain their respective historical non-finite behaviour.

This removes a duplicate estimator and scorer. B1.8 still chooses a
capability. It does not establish execution or choose the answer for a
comparison status (B1.9). No change to the strict inventory is requested.

### Independent END prior

Numeric section version 1 assigned the same prior counts to the word
gate and the probability of END following an answer. A class-addressed
model ignored the former gate's counts but still used its prior for END.
Version 2 requires `numeric-read/2` and an explicit `end_prior` object
with decimal strings `a` and `b`. A declaration cannot require both
versions. Version 1 continues to load using its historical meaning. A
v1 field edit is a joint intervention on two v2 fields. No archive is
rewritten. Newly saved sections require a v2 reader.

The Rust `NumericData` literal now needs an `EndPrior`. For the old
meaning, construct it from the original gate parameters before changing
the address or the gate. The low-level Python constructor converts the
old arguments at the Rust boundary. Composition lowers the declared
prior with the same shared observation estimator and the same order
of floating-point operations. A zero post count disables the END term. Section writing, loading and direct binding refuse
negative counts and any nonfinite sum in the estimator's original
order `(post_n + a) + b`. Even individually finite fields can otherwise
overflow and silently remove the END contribution. An explicit distinct prior changes operator identity even
when the term is disabled. Equal priors retain the historical hash.
The historical gate parameters remain hash inputs. Its inactive counts
stay in the checkpoint to support an explicit switch back.

The original 630-arm register follows the v1 field mapping. Compare the
additional independent interventions in `tests/dependencies/context.rs`.
On class addresses, perturb the old gate alone, both fields together
and the termination prior alone. Compare answer and post-answer rows,
with the observation enabled and disabled, and restore the original.
This removes a hidden parameter dependency, without retiring a policy.

### Categorical observations (B1.9)

At model admission, exact-memory unigrams and status-conditioned
answers resolve sparse or dense observations against the same additive
prior rule. Counts are accumulated by ordered outcome ID. Normalise
once over that support. Preserve the total order already used by the
model. Unigrams sum in token order. Answer rows use pairwise summation
over the sorted answer vocabulary. The order test in exact_memory uses
17 outcomes where changing the reduction changes the resulting bits.

A status with no counts supplies no row. An explicitly counted all-zero
row with zero smoothing stays in the checkpoint and supplies no read.
A zero-mass unigram still refuses admission. Reject negative, nonfinite
and overflowing observations before publishing a model. The prior and
counts remain inspectable. The answer table stores up to three extra
dense rows, eight bytes per answer per populated row. It materialises
labelled outcomes only when consumed. Wire data and call signatures
are unchanged. The status itself still comes from graph comparisons.
This removes a per-read estimator. Compare the missing status, smoothing,
perturbed counts, and ordinary downstream distribution before any
independent recount. Preserve the distinction between status-conditioned
answers and capability selection from multiple feature observations.

### The exact memory observation (B1.3 and B2.1)

A section used to accept a probability row from one context with
the gate of another. ExactMix::apply now takes only the base row,
memory and history. It obtains both outputs from the same suffixes.
The graph operator uses the same read with its addressed Token nodes
and prefix. ExactMixStep::mix is internal. Use the operator on the
graph to execute a stage. The Python section method keeps its
signature. Its explicit history remains a section inspection input.

Each suffix extends the preceding packed key. Resolve the range once,
preserving exact integer counts for feature evidence and ordered
double sums for discounting. Refuse unused vocabulary bit patterns
at import. Keys longer than 64 bits give no address. No rewriting of
checkpoints. The fixed coefficient in log space and the learned
probability gate retain their units, floors and different support.
This deletes the second context lookup and the opportunity to mix
unrelated observations. It does not retire either numerical policy.
