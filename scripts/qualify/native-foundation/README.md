# Default learner native records experiment

Review separately after the lexical prototype. Both experiments branch from
`5d0161a48ac21c2092b014fef49d4ab4594c7415`. This change affects the default
learner only and requires a separate decision on format 3. No migration or
old-format reader is included. Keep old repositories with the exact base engine.

The existing [execution plan](../../../docs/model.md) still drives computation.
This replaces blocks of twenty stories and byte-encoded numbers with ordered
Story nodes and Knotrail Text, Uint, Float and Bool properties. Definition,
evidence, qualification, promotion, allocation, dependency and standing retain
their roles. The language rule, inference identifier and input limits stay fixed.
Revisions, report hashes, inspection labels and occurrence references change.
For each coordinate the public block ID and digest now identify one story.
The persistence test inspects native properties and reopens the original and
appended revisions. Statistical fitting remains in Rust in Foundation.

## Paired results

[Measurements](measured.json) from three fresh pairs per size on Apple silicon.
Each input repeats the public 100-story lesson to isolate representation cost.
9,000 leaves room for the append under the 10,000-story limit.
Wall times are medians in ms including process startup. Open runs info.
Prediction includes reopening. Memory is maximum fit RSS in decimal MB.
Storage includes the database and any companion files immediately after fit.

| Stories | Schema | Bytes | Fit ms | Open ms | Predict ms | Fit MB |
|---:|---|---:|---:|---:|---:|---:|
|100|2|118784|74.32|8.28|9.06|6.54|
|100|3|139264|73.39|9.27|9.18|6.95|
|1000|2|237568|369.09|15.01|15.52|9.50|
|1000|3|442368|344.77|14.82|14.97|11.12|
|9000|2|1318912|2803.28|58.76|62.30|36.45|
|9000|3|3170304|2409.56|55.50|58.74|48.14|

Each pair agreed on every compared CLI result after separately checking pin
identity and parent transitions and excluding revision-dependent report hashes.
The comparison covers the returned prediction up to 32 choices, greedy and
seed-7 generation and the 75-target evaluation at the initial pin, with the
second computation disabled, after restoration, after append and on reopening
the initial pin. The restored and historical results matched the initial results.
This checks the public outputs on a small fixture. It gives no general speed or
language-quality claim and does not test a combined lexical and default branch.

## Reproduce

Build the release CLI in a separate checkout at the base revision and here.
Set BASE to the absolute path of the base checkout. Use a Unix host with wait4.

```sh
(cd "$BASE" && cargo build --release --locked -p qlm-cli)
cargo build --release --locked -p qlm-cli
perl -e 'alarm 480; exec @ARGV' python3 -B scripts/qualify/native-foundation/compare.py \
    "$BASE/target/release/qlm" target/release/qlm target/default-comparison.json
```

## Cross-platform exchange

The [checkpoint exchange](../../../.github/workflows/lexical-exchange.yml)
also carries a default learner database and its companion files. The
[public example](../../../crates/qlm-api/examples/foundation_exchange.rs)
writes four revisions and then reopens every pin. Readers on macOS, Linux
and Windows must each replay the original fit, withdrawal, restoration and
append from all three producer repositories, without any refit. Each read
checks the producer's exact revision and the complete prediction digest
for five prompts, greedy and seed 7. The intervention must change probability
mass and restoration must recover the original predictions exactly.

CI also compares these prediction digests across independent fits after
checking and excluding each model's revision field. The workflow logs the
producer pins separately. This tests portable reopening and prediction on
the fixture. Platform logarithms in default training can affect gain fields,
so the workflow does not assume that all independent fits have the same pin.
The lexical fixture keeps its separate strict cross-fit pin requirement.
