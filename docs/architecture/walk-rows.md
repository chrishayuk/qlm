# Ordered reads over borrowed graph rows

The working graph supplies exact edge occurrences. A read of one relationship may yield several hops through a reified value. Every path keeps its selected edge, optional through edge and arrival. Repeated starts and equal edges retain their order and multiplicity. A reader can pool destinations only after offering each eligible path to the observer.

The shared expansion order is start, first hop, then its second hops. Preserve the multiplication order of the second-hop factor and the two row scores. Validate the start before fetching a row. Emit the first path before requesting the second row. Refusal stops traversal. Discard partial output on failure. A destination excluded from output can still be an intermediate. The path budget counts excluded paths.

Ordinary rows use one boxed slice. Compact spare capacity before expanding an inner row. Prepared rows retain a shared slice per visited source for this visit. Neither representation owns the underlying edges. The graph borrow bounds the lifetime of both. The change removes the ordinary reference-counted conversion. Scoring, selection, mutation and budgets stay with their existing owners.

The consumers are the occurrence reader and prepared slot reads. See [Walk](../../crates/qlm-block/src/reads/walk.rs) and [regression controls](../../crates/qlm-block/tests/state/policies.rs). No change to acquisition, rejection policy, the model format or CLI. DB-75 remains open for physical work and scratch accounting. No lost-identity or debt entry is closed by this extraction. Both readers use [Knotrail’s visitor](https://github.com/chrishayuk/knotrail/blob/32e9cc0c66f5e178f0288dcacf815edda4108015/src/lib.rs) for expansion. See [ownership and exit tests](knotrail.md).

For a second hop, evaluate `(factor * first) * second` in that order.
Regrouping can change floating-point results. The observer must be able to
refuse the first path before the provider requests another row. A path
budget bounds emission, while building a row may already have inspected
edges and allocated memory before the first callback.

Run the focused checks with `cargo test --locked -p qlm-block --test state`. For ordinary replay use the [bundled development checkpoint](../../apps/workbench/testmodel.md) and compare all output rows on the same inputs. Preserve the runtime revision separately when binaries differ.
