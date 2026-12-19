# Native acquisition drivers

These are the supported entry points for prepared-corpus preflight on the engine branch.
The source is the driver pair from #247 at 18fa807e, with vocabulary, document grouping,
row selection and encoding delegated to Rust. Do not use the experimental branch for a
new fit. Model fitting and promotion remain paused pending guardian and delivery acceptance.

Build the extension from this checkout with `make build`. In this directory, pass the
Python package parent directory, the prepared population directory and an unused output
path to `fit_n0a.py`. For `fit_n0a_x.py`, pass the package parent, registered base checkpoint,
population directory, held-out directory and an unused output path. Omit `--fit` for both.
Preflight checks the registered inputs, reports the plan and writes no checkpoint.

Rust checks the pinned manifests, text and story ID bytes before returning any rows. IDs
are global across the declared splits. Within one split consecutive equal IDs denote
sentences in one story. The source is already tokenized. Case and punctuation are retained.
The vocabulary uses the full statistics population even for a cost slice. The readout cap
is in sentences. The two held-out caps are in predicted positions and preserve whole stories.

## Prefix qualification

Count one END before each story and after each sentence. Use the same returned prefix
as the initial mixture context and the format-3 exact prefix. The initial END is never a
prediction target. At order five a long enough story gains one five-gram. A prefix has no
predecessor, so it cannot by itself add a left extension to a lower-order continuation.
The synthetic test in fit::corpus checks both effects. No extra END or cross-story window
is introduced to manufacture such evidence.

After clearance, compare the frozen document-reset control and the new counts on the same
held-out stories with fixed base, mixture weights, order, floor and discount. Report first
token and positions two through four separately from the rest, including log loss, total
mass, support counts, cost and story-level uncertainty. Report any refitted comparison
separately. Keep B2Y frozen. This statistical comparison cannot establish causal addressing.

## Remaining authority

Python still declares settings, orders kernels and assembles checkpoint inputs. The Rust
CLI must absorb those responsibilities. Independent references, including control_x.py,
stay in the experiment archive. Neither driver imports them. The engine's format-3 test
checks the aggregate fit and validation losses against ordinary reloaded graph sessions.
The make test-py target runs both that contract and the driver checks. No Python debt ID
is retired by this import. Review the current main-side call sites when removing the
remaining driver orchestration. Never reintroduce an old solver to satisfy a deletion check.

## Qualification still required

The cached-value budgets are named in the driver settings and recorded in provenance.
They exclude optimiser and gradient workspace. History length, ftol and gtol are inherited
from the previous SciPy configuration. Acquisition convergence owns the bounded-slice
comparison with the historical optimiser on identical frozen rows. Before a registered
fit, report both objective differences relative to ftol times the loss magnitude, declare
parameter tolerances before observing results and measure peak resident memory, including
all gradients and the two dense mixture rows per position. Delivery adjudicates parity
and resource use. Keep verification outputs outside the model lineage.
