# Native lexical graph prototype

See [bulk publication](BULK.md) for the current writer and verified edit path.
The timings and pins below describe the earlier native prototype.

Local experiment against `5d0161a48ac21c2092b014fef49d4ab4594c7415`.
The opt-in predictor, training split and proposed spellings stay fixed.
The graph schema, revisions and storage costs change. Use the archived base
checkout for its original repositories. The default learner has a separate
review branch.

## What drives a prediction

The supplied operation is weighted suffix prediction. The learned quantities
are the retained suffix identities, following-event counts, check evidence
and resulting contribution decisions. The representation replaces the
application's framed pages, split evidence ledger and global exception slot.
All durable state lives in one ordered2 revision.

| Address or relationship | Meaning |
|---|---|
| LexicalModel 4 | Reads SuffixPredictor 2 and Inventory 3 |
| Observations 1 | Ordered Observed links to one Story per ordinal, starting at 1000. Each story is literal Text |
| SuffixPredictor | Names the schema, maximum suffix length, minimum support and checks, gain threshold, fit boundary, observations and Marginal 5 |
| Inventory | Records each retained Span with a stable use identity |
| Span | Literal key bytes, including possible partial UTF-8 scalars. An adjacent SpanEvidence node holds the typed measurements |
| SpanEvidence | Uint train, checks and nonzero next-event counts, Float gain_bits. Event 256 means stop. MeasuredOn identifies the observations and ComparedWith identifies the immediate shorter suffix evidence or the marginal |
| Contributes or FrequencyOnly | The original local screen. A failed span can still participate in the frequency proposal control |
| Permitted or Withdrawn | Editable standing for that key. Independent of screening, retention and the fit/check split |

A span ID uses 59 bits of the Core content pin in a reserved namespace.
The full key must agree. A collision refuses publication. Equal strings in
different stories keep separate occurrence addresses. Retained aggregate
evidence links to the ordered population. Recover individual witnesses on
demand from the revision, story ordinal and half-open byte positions. This
avoids persisting every suffix match. The only Bytes property holds a literal
spelling. No application compression, packed counts or sidecar is needed.

[Reopen](../../../crates/qlm-lexical/src/graph.rs) verifies the revision
with Core and Learn, checks the ordered relationships and reads the stories.
[Projection](../../../crates/qlm-lexical/src/graph/projection.rs) builds the
disposable trie from the marginal and per-span next-event counts and both
roles on each span. Word lookup uses the ordered stories. The separate
observation audit returns only success or failure. It verifies membership,
evidence and screen decisions by replay, including exact gains. It cannot
supply counts to the predictor. This remains a full audit on every open.

The counterfactual test changes only the native histogram for `un` at fixed
support, then independently changes only its contribution role. Each internal
projection changes the `un` prediction and preserves the `n` control.
The audit rejects both inconsistent graphs. The public intervention is a
standing edit. Tests exercise withdrawing `n` and `un` together, cancelling,
rejecting stale or duplicate changes, selective restoration in either order,
exact restored graph content and prediction rows, historical reopen and
append through a change of screen. Restoring permission never changes a
failed screen into a pass. A withdrawal does not erase other ways to spell
the same text.

**Scope.** This change gives individual predictive authority to spans. The
historical word and prompt components still compute directly from the stories
and current text. Their half of the mixture has no independently addressable
vote evidence or standing. The [earlier comparison](../../../docs/lexical-qualification.md)
measured 1.4738 bits/byte for that component alone and 1.3910 with spans on
a different population. The next review should require independent source
interventions before promoting those relationships for reuse.

The [public Rust API](../../../docs/api.md) supports atomic batches. Append
refits the extended sequence and preserves standing by key. The existing
suffix search can still use observations regardless of current prediction
permission. There is no separate scientific qualification or discovery grant
in this consumer. Core 0.10.2 stores and addresses the knowledge. Learn 0.1.0
supplies pinned replay and paired scoring. QLM still owns the language rule,
screen and interpretation of authority. A broader Learn role is a design goal.

## Paired replay

Three fresh fits per engine and size on macOS arm64. Each phase runs in a
separate process. The OS file cache can be warm. Times are median milliseconds
inside the Rust calls. Storage sums all repository files after fit. Memory is
the largest process peak RSS across the three repetitions, in decimal MB.
Prediction time excludes open and verification. Prediction process RSS in
the JSON includes both and the verification buffers.

| Input | Engine | Disk bytes | Fit ms | Open ms | Predict ms | Fit MB | Open MB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1,000 natural | base | 17895976 | 249.70 | 197.10 | 247.51 | 85.54 | 71.32 |
| 1,000 natural | native | 391819600 | 3217.27 | 3407.81 | 262.39 | 2327.33 | 573.41 |
| 100 synthetic | base | 303104 | 46.13 | 2.85 | 13.61 | 5.96 | 5.72 |
| 100 synthetic | native | 5750784 | 130.99 | 43.39 | 19.34 | 49.82 | 16.33 |
| 1,000 synthetic | base | 569344 | 51.26 | 8.90 | 13.84 | 8.11 | 7.00 |
| 1,000 synthetic | native | 10612736 | 157.66 | 75.60 | 17.44 | 82.56 | 22.87 |
| 10,000 synthetic | base | 5009408 | 128.24 | 76.77 | 17.31 | 39.19 | 28.41 |
| 10,000 synthetic | native | 85200472 | 1026.13 | 1054.54 | 22.74 | 523.39 | 132.51 |
| 100,000 synthetic | base | 15052800 | 679.45 | 700.96 | 52.80 | 115.87 | 93.09 |
| 100,000 synthetic | native | 112970080 | 1851.87 | 2197.72 | 53.45 | 692.96 | 227.77 |

The [natural base](baseline.natural.json) and [native](native.natural.json)
runs use a previously exposed [pinned population](../lexical/natural.json).
The first 1,000 stories produced 294,837 keys with 20,662 contributing.
100 held stories have 71,982 bytes and 100 stops. All 72,082 rows of 257
probabilities agreed bit for bit, including partial UTF-8 prefixes. Both
models scored 103565.27884046645 bits or 1.438766342147571 bits/byte.
The [synthetic base](baseline.json) and [native](native.json) runs cycle the
public ten-line lesson with a number modulo 113 and a Unicode suffix. Each
timed batch runs 494 prefixes 32 times. At 100,000 stories this produced
only 63,771 retained keys. This fixture cannot establish real 100k capacity.

[The same driver](driver.rs) hashes the raw binary64 rows, then checks
complete scores and stop costs, ordered proposals including sources, spelling
and prompt identities and ranges, and 32-byte greedy and seed-93 generation.
Proposal pins are checked against their own model and excluded from the
comparison. A separate digest covers all observed retained keys and their
evidence from the first 1,130 stories or the entire shorter input. This covers
one full synthetic period. Each digest matched across revisions and trials.
The [local exchange receipt](exchange.txt) reproduces the [old behavioural
digest](../lexical/exchange.txt) at a new pin. Cross-OS exchange for this
schema remains unverified. These are representation checks. The [noise and
rare-structure results](../../../docs/lexical-qualification.md) still apply.

## Known scale regression

The first writer could not establish support for a natural 100,000-story fit on the 128 GB host. Earlier packed experiments reached that scale.
An independent reviewer measured 2.5 million spans at 10,000 natural stories.
These are approximate single runs under shared load, supplied during review.
The append observation predates the selective writer below.

| 10,000 stories | Packed | First native writer |
|---|---:|---:|
| Repository | 165 MB | 3.4 GB |
| Peak fit RSS | 0.85 GB | 19.5 GB |
| Fit | 2.3 s | 43 s |
| Withdraw one | 3 s | 46 s |
| Append one | 4 s | 181 s |

The reviewer's estimate of 170 GB at 100,000 natural stories is an
extrapolation for the original edit-based writer. See the linked bulk experiment for current measurements.

## Append publication

An append still refits all observations because the fit/check boundary can
move. Only new stories, changed split information, marginal counts, new
keys, changed evidence and changed contribution links need publication.
Stable identity, provenance and standing links survive in place. The original differential writer replaced one full membership row when new keys interleaved. The bulk follow-up appends members in discovery order.
A regression test compares the edited graph state to a fresh fit with the
same withdrawal and rejects redundant node writes, covering both stable
and growing inventory. A test-only digest checks every ordered key, fit and
check count, gain and screen flag against the frozen 5d0161a4 reference.

[One-story benchmark](../../../crates/qlm-lexical/examples/append_cost.rs)
on the first 1,001 entries of the same SHA-checked training stream. Fit
1,000, append the next story, measure repository growth including companion
files after writer close, reopen and compare final Core state. The supplied
stream stays external. To reproduce the original writer, copy the example
into the same path in an isolated checkout of `114d864f`. Run in both trees.

```sh
cargo run --locked --release -p qlm-lexical --example append_cost -- "$TRAIN"
```

[Three trials per writer](append.json) produced the same parent and final
Core state (`d0d0ef5a…`) every time. The child revision pins differ because
the edit lists differ. Of 590,680 nodes, 4,526 were added or changed.
The inventory stayed at 294,837 keys. Both versions retained 20,701 screen
passes after append.

| Writer | Repository growth in bytes | Median append ms |
|---|---:|---:|
| 114d864f | 182593528 | 11420 |
| Selective | 20284272 | 4633 |

The clock covers the public append call, including prior verification,
refit and publication. Later rereads and the independent node census are
excluded. Timings vary with host load. Growth counts all files in a fresh
directory, including any companion packs. The 88.9% reduction measures a
fixed inventory. Growth with new keys also pays for the inventory row.

## Requirement for Knotrail Core

The natural fit consumed 2.33 GB peak process RSS and the repository grew
21.9 times. The entire edit set, graph and temporary verification data
contribute to process memory. These measurements do not isolate Core's share.
Request bounded-memory bulk publication of native ordered2 declarations,
verified traversal of one pinned revision and small standing edits without
materialising unrelated history. Preserve the atomic head check, ordered
dependencies, distinct identity and historical replay. QLM must keep the
native model inspectable. No real 100,000-story resource estimate follows
from these two workloads.

## Reproduce

From the checkout root on Unix with wait4, compare the committed receipts
without any training data. Use a separate clean base checkout for a new run.

```sh
d=scripts/qualify/native-lexical
python3 -B "$d/compare.py" "$d/baseline.json" "$d/native.json"
python3 -B "$d/compare.py" "$d/baseline.natural.json" "$d/native.natural.json"
cargo test --release --locked -p qlm-lexical
cargo test --release --locked -p qlm-api --features foundation2 --lib tokenization::tests
perl -e 'alarm 1200; exec @ARGV' bash "$d/reproduce.sh" "$BASE"
```

For the natural comparison, add the original NUL-separated training stream
and JSON panel paths as arguments two and three to reproduce.sh. The script
checks both SHA-256 values before sampling the prefix. Neither input nor any
model files are distributed here.
