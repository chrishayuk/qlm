# Engine recount for issue 322

This is an implementer inventory. It includes the operator budget change from
#320 at c882c78f and excludes the capability and direction pilots. It uses
the categories in [the guardian review](https://github.com/chrishayuk/qlm/issues/322).
The [independent combined assessment](https://github.com/chrishayuk/qlm/pull/323#issuecomment-7951978029)
reviewed 3964c6f4 on c882c78f. The counts below use its policy and loop definitions.

| Measure | DEL4 Stable e324a565 | 138059bf | 3964c6f4 | e35cecbd |
|---|---:|---:|---:|---:|
| Decisions outside Selection::apply, counting distinct policies | 10 | 14 | 14 | 14 |
| Optimisation paths outside the shared fitter | 5 | 8 | 6 | 6 |
| Copy and reuse mechanisms | 3 | 5 | 5 | 5 |
| Read-specific mixture policies | 5 | 8 | 8 | 8 |
| Transitional state paths | 8 | 10 | 10 | 10 |
| Fit, example and benchmark allowance overrides | — | 5 | 0 | 0 |
| Added structural allowances since Stable | 0 | 3 | 0 | 0 |

## Changes after integration at 42a37bc8

The historical counts above are unchanged. Under the same policy definitions
the Engine branch still has **14 decisions, five copy and reuse policies,
eight mixture policies and ten transitional paths**. The six optimisation
sites at 3964c6f4 now have four independent loops or reductions. Value fitting,
decoder Newton and rule search remain, plus one interval loop. Golden-section
and bisection still have distinct objectives and stopping conditions. Both
use the same bounded interval update and cancellation check. Selected likelihood
now uses the shared log-sum-exp. This counts code sites, with no claim that
two mathematical objectives disappeared.

* Fixed and gated branches use the same normalisation and scatter. The
  evidence determining branch mass still differs. Other policy families
  include exact memory, selected contributions, mask evidence, spelling,
  story correction and the evidence read.
* The structural ledger matches Stable. Copy, reuse and selected reads
  used the ordered extremum in `address::best` at 1db62eb1. The remediation
  below deletes that implementation.
  Both optional `run_limit` fields still permit omission for disabled runs.
  Active run evidence requires a positive limit.
* At e35cecbd DB-67 replaced the two live prefix comparisons with a derived working
  graph index in `qlm_wgraph::occurrence`. Each entry names the
  follower Token. Its preceding stretch and the stretch at the pending
  gap are slices of the same directed path. Every Token remains present,
  including unmatched and detached occurrences. Form equality identifies
  a surface, never a referent. Use `Graph::incoming` with the membership
  relation and the Token ID to recover clause membership before pooling.
* The row records both resolved-form and structural lengths in one walk.
  An END with a detached form still marks a boundary for reuse. The copy
  gate requires two attached matching forms. A consumer restricted to one
  sentence can use `Span::within_sentence`. A shorter request cannot see
  a boundary beyond its limit. The flat copy parity fixture calls the same
  traversal. No task, query annotation, learned feature or reader was added.
* The graph validates each path against ordered Token IDs, form targets and
  boundaries. An edit that changes them replaces the row on the next read.
  The graph holds one prefix, with at most one additional comparison per
  witness per additional depth. The physical allowance covers replacement
  of both old and new rows. Replays rebuild the index. It is derived from
  editable source links and cannot be edited independently. That version had no match edge or provenance of its own.
  DB-73 tracked the retained allocation outside StateBudgets. The index keeps
  all witnesses. Reuse still selects just one per form and the downstream
  selected read still pools members. LI-10 remains open.
* The session combines maximum working requirements and additive persistent
  node growth. A candidate implements Operator and is excluded from the
  frozen parent's prediction. Other registration sites for a new stage remain.
* The model value executor, enumerators, private document stores, generation
  loops, samplers, supported sections and closed feature sets are unchanged.
  The new code introduces no task or stage. A plain Native 1 checkpoint
  still has no reason to depend on a form edit.

## Membership projection on top of #324

Clause fitting and the selected read now use one unique-source rule in
`cycle::selection`. Repeated Tokens in a source supply one word. A second
source excludes the word even at a weight of 1e-12. This deletes a duplicate
implementation. The counts above for decisions, mixtures, copy, optimisation
and transitional state do not change.

`SelectedRead::support(graph, limit)` borrows the live graph. Its witnesses
identify the query, source, member Token, form, resolved row, both path
weights and admission reason. The original view summed weights at
a join. The graph now exposes the incoming edges via `WeightedPath::trace`.
Equal scores propagate once. Conflicting scores refuse the projection.
A report over its caller's limit fails without a partial result.
`Support::decision(base)` applies the same redistribution, strength and
contribution as prediction to a supplied input row. It does not trace the
sampler or construct a durable reference for a later computation (LI-11).

A selection weight must be finite and positive before entering log space.
Underflow refuses the entire write before graph mutation. A zero source
score on an edited graph refuses the read. Removing the edge instead
removes its support. Positive weights and omitted edges keep their
previous semantics.

## Reproduction and limits

Use separate Cargo target directories for different worktrees and check
the revision in each CLI header. The shared-target regression alternates two worktrees and checks
the clean and dirty revision strings.

The two compared Rust CLIs run the same frozen COMPOSE-005 inputs through
`qlm fit REQUEST OUT PROGRESS 2026-12-22T00:00:00Z`. Requests preserve
the original parent and all decimal digits. Only the task field is added
to the archived command inputs. Compare the entire result object, arrays
and vocabulary, then compare `qlm run CHECKPOINT` responses with the
same JSON lines on standard input. A change of engine identity changes
provenance and derived checkpoint IDs. Check raw replay within each build
before accounting for the revision string across builds.

The structural visitor covers the registered Rust source directories.
It does not cover bench Rust. No new exclusion was added. A comparison of
the site ledger against Stable must show no added lines. Production tests
cover fit requests, equal-width vocabulary permutations, alternate cache
entry points, edge edits and retry after a refused write. Neither typed
fit success nor exact equivalence is evidence of better language quality.

## Occurrence review of e35cecbd

The counts in the table also apply to this follow-up. DB-67 keeps its
original exit. The second comparison was deleted, but a match still lacks
an addressable relationship and provenance of its own. Token provenance
identifies the follower alone. DB-73 owns the remaining cache allocation.

### What the intervention checks measure

Use the Rust tests below with the same words, parameters and limits in
each pair. A score, membership of a normalisation group, and final log
probability are separate observations. Only invariants of the actual
reduction are tested for bit equality. The rerun uses no fitted params
from the probes.

| Check | Intervention | Required observation |
|---|---|---|
| C1 | Change the last occurrence of form 3 to form 1 | The shorter match grows from zero to one. The winning Token and feature bits for form 2 remain fixed. Removing 3 changes the group mass. Undo and an independent edited rebuild agree bit for bit. |
| C2 | Exchange two links at fixed Token IDs | The winning follower moves from place 5 to 2. Its run falls from four to two and its probability falls. Word 1 keeps its active feature. The zero-weight shifted control can change. |
| C3 | Add unrelated edges and an attribute | Reuse and clause evidence, protected rows and the cached allocation survive. A logged control edge leaves copy unchanged. A second form edge, even at END, refuses. |
| C4 | Detach the first member of the only matched copy pair | Matched mass loses exactly that place's weight. The positive coefficient lowers the gate. Other features stay fixed. The unrelated detach leaves the reading and row unchanged. Undo retains the logged intervention marker alone. Full replay includes that marker. |
| C5 | Compare every follower with the flat resolved-form traversal | At depth two the form counts agree before and after detached END and interior links. The structural boundary remains visible. |
| C6 | Allocate forms in reverse order and permute the flat copy IDs | Shifted evidence follows first active occurrence order. Match lengths, witnesses and row bits stay fixed. This intentionally changes shifted controls where allocation order diverged from occurrence order. |
| C7 | Remove an inactive witness or shorten the winning match | Inactive removal leaves all row bits equal. Shortening lowers the probability of 2. Unaffected outsiders keep their bits. |
| C8 | Read depths 2, 8 and 2, reverse the order on a cold clone and repeat after edits | Shorter views clip the same deep row. The stored depth stays eight. The test checks copy spans and reuse predictions separately. |
| C9 | Redirect the third CUP at fixed clause membership | AND starts the second clause. Another AND within that clause stays unique to it. Redirecting to the first holder instead excludes that holder as shared. Either change admits CUP. All outcomes outside both member sets keep their bits. |

In C1, the gate keeps the native mass of used words. The sole active run
term multiplies the weight of word 2 by three. Its probability is therefore
`0.15 M / (M + 0.10)` where the original mass M falls from 0.60 to 0.35.
The winning score stays fixed while the probability falls from about 0.129
to 0.117. In C2 and C7 the unchanged terms share a normaliser. The tests
compare their log odds within 1e-14 because subtracting two rounded log
probabilities need not cancel the common term exactly. The tests compare
protected entries and restored rows by bits.

```sh
cargo test -p qlm-wgraph --lib occurrence::
cargo test -p qlm-wgraph --lib path::
cargo test -p qlm-block --lib occurrence::reuse
cargo test -p qlm-block --lib redirect_keeps_same_clause
cargo test -p qlm-block --test compose_sections copy_match_depends
```

### Admission and malformed inputs

Copy can read extended inputs while retaining the original END row.
Clause and reuse retain their token and vocabulary constraints. A malformed
candidate index or NaN cannot win the selected read. Duplicate outcomes
refuse fixed redistribution. Duplicate edges with identical source, label,
qualifier and endpoint refuse a weighted traversal. Paths through different
sources may still meet at a Token. A relabel of a single form edge preserves
its position in both adjacency lists, including after detach and reattach.
No allowance was added to the structural register.

## Engine remediation relative to 1db62eb1

The following changes remove implementations. The strict policy inventory
remains 14 decisions, 8 mixtures, 5 copy mechanisms, 6 fit policies and 10
transitional paths pending review. Counts of loops are separate.

| Item | Deleted implementation | Replacement and evidence |
|---|---|---|
| U2 in #327 | Independent operand ranking in the kept derivation and whole graph | Both use `feature_operands`. The unit test covers an absent value, filtered earlier input, two constants and a Result. |
| DB-4 in #327 | Inline normalization in story opening, session and story base rows and evidence corrections | Shared ordered reduction. `conditional_scores_preserve_rounding_masks_and_subtotals` checks repeated indices against their actual running values. |
| DB-4 follow-up | Slot boost, clause likelihood, conditional invocation and cycle normalization loops | Selection owns the arithmetic. The conditional prior is added before subtracting log Z. A masked cycle row retains its all-negative-infinity sentinel. |
| DB-68 | `address::best` and `cycle::by_score` | Selection ranks by proposal order on ties, retaining the cycle's IEEE total order. Compare every prefix with stable sorting. The thresholds and gates remain separate policies. |
| LI-11 | Endpoint summation in `WeightedPath` | An equal-score diamond expands the joined endpoint once. The trace preserves both incoming edges. An identical edge is malformed, as on #324. Conflicting weights now refuse instead of summing or imposing a new preference. This is a deliberate semantic change outside the frozen one-hop cases and requires review. |

The extended-input copy test distinguishes a legal extended successor
from the excluded unknown row. The extra candidate changes the denominator.
Changing only an opening ID leaves the entire address and match unchanged.
C5 tests literal boundary positions and a crossing with a detached END.
C9 checks the partition after redirecting CUP to BEN, a non-cut word.
The shifted control tests detach and restoration in both form allocation orders.

### Engine follow-up on 43a1ec80

DB-65/68. Removed `Branches::decide`, `share_out` and `distribute`.
`Selection::redistribute` admits one proposal, checks its outcomes and
derives the partition from the actual row. No caller can pass masses
calculated from a different row. The fixed constraint preserves member
mass. A gate may move mass between members and the unprotected
complement. Their statistical assumptions still differ. Retain both
policies in the strict inventory pending independent review.

LI-11. The path trace now returns the completed support and scores
together, bounded by a caller-supplied link count. Distinct qualifiers
to one destination retain both roles at equal weight, with one score.
A repeated identical role or conflicting route weights refuse the
entire walk. Per layer, each reached node expands once over at most
the graph edge limit. The test reverses insertion order and checks
shared suffixes and a one-short trace budget. Invalid floating-point
ranks sort last, avoiding non-transitive comparisons on NaN. Ties
between valid candidates keep their original order.

### Value-table fits (DB-69)

Against 2ec4f067, the joint and row value-table fits no longer drive
their own iterations. The same native driver now advances the existing
native fits, row Newton, row L-BFGS and joint L-BFGS. It owns line-search
refusal, history updates, accepted-step installation, iteration limits and
evaluation accounting. The objectives retain their gradient norms and
stopping predicates. Only Newton requests curvature, and refreshes it at
an accepted point. No inventory allowances changed. The callback named
`objective` returns loss, gradient and optional curvature, as distinct
from the architecture visitor's decision call `evaluate`.

Run `bench/compose/value_parity.rs` with rustc against each release
qlm_block library using two Rayon threads. On the local check, 35 traces
of steps 0, 1, 2, 3, 7, 16 and 40 matched across five cache and direction
choices. The 164777 output bytes include all table bits and work counts.
SHA-256 was `788a34f88d9f87b0d1c5c99fa8b0034bc741af2cec39592b0bb63197cfcb76c7`.
These synthetic trajectories leave frozen refit verification to Delivery.

This removes the separate driver for B4 item 4. Count five remaining
outside the shared driver if accepted under that definition. The six
mathematical tasks are still distinct. The decoder's damped projected
Newton step, active set and fallback step need a separate parity check.

### Graph occurrence relation under review (DB-67 and DB-73)

The graph no longer owns a second index or a mutex for matches. The
pending gap is the last Token in sequence order. Its ordered
`occurrence.match` edges point to all follower Tokens. The weight is
the structural distance and the qualifier records an END. Each follower
has a single `occurrence.source` edge pinning the compared Form or the
Token itself when unresolved. That weight is the resolved-form distance.
These lengths are measurements. A zero length supplies no evidence.
The ordered path identifies the preceding spans. Form equality does
not collapse endpoints. Use the Token to recover provenance and membership.

Before the distribution region, the chain combines demands, checking the
strictest width and token bound, and prepares the longest depth once.
Copy and reuse clip the same spans on read. Two attributes on the first
allocated Token name the current anchor and depth. A new gap retires
all old match edges. At n Tokens, the relation has 2n edges, including
n matches on the anchor, one pin per Token and no history of previous
gap projections. Read handles borrow the graph. The graph checks ordered
endpoints, boundary flags and source pins again before serving a row.
The ordinary edit log reconstructs previous gaps. A standalone graph
with no materialised relation can still obtain a transient projection
from the same traversal. That path is not evidence of stored use.

Graph tests cover a single edge short at 1,024 Tokens, unchanged graph
and mutation revision, increasing depth, malformed pins, detached END,
edits and restoration. The copy test also checks whole-graph equality
after undo. An initial replacement appended a pin after a sequence
edge, and a rebuild moved the anchor pin past its matches. Both failures
were visible only in ordered graph comparisons. The common edge update
now preserves source position and reverse membership. Every source pin
is installed before the current match edges.

`bench/compose/occurrence_space.rs` compares one eight-deep gap at
a repeated input against the index on 2ec4f067. Compile the same source
with rustc -O against each release graph library, using
`--cfg materialise` only for the edge version. Run three fresh processes
per length under macOS time -l. Local medians include the first preparation
and one read. RSS includes process startup and the underlying graph.

| Tokens | Index µs | Edges µs | Index peak bytes | Edges peak bytes |
|---:|---:|---:|---:|---:|
| 256 | 27 | 53 | 2654208 | 2736128 |
| 1024 | 85 | 198 | 4063232 | 4145152 |
| 4096 | 441 | 987 | 10190848 | 10223616 |
| 16384 | 2773 | 5893 | 27607040 | 29818880 |

This measures one gap under concurrent builds. Complete prefix traversal
still costs quadratic total work when every gap demands a read. Neither
DB-67 nor DB-73 is cleared pending independent edit, frozen row and cost
verification. The distinct prediction policies and LI-10 pooling remain.

### Every prefix of the same input

Use the same source and release libraries as for the single gap. Add
`prefix` after the token count to start the timer before the first append
and demand a row at each prefix. With no mode argument or `one`, only the
last row is demanded. The following builds in separate checkouts use fresh
target directories to keep the linked graph libraries unambiguous.

```sh
cargo build --locked --release -p qlm-wgraph
rustc --edition 2021 -O -Dwarnings -L dependency=target/release/deps \
  --extern qlm_wgraph=target/release/libqlm_wgraph.rlib \
  --cfg materialise bench/compose/occurrence_space.rs -o target/occurrence_space
target/occurrence_space 2048 prefix
```

For 436885f8 use the same benchmark source and omit `--cfg materialise`.
The graph source for the edge case is ce46b31e. The two release workspace
libraries in this run had identical graph sources to those revisions.
Each trial uses a fresh process. The table gives independent medians of
three runs during builds, in microseconds.

| Tokens | Index total | Index prepare and read | Index scan | Graph total | Graph prepare and read | Graph scan |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2901 | 2470 | 134 | 6980 | 6502 | 124 |
| 512 | 11313 | 10169 | 503 | 26606 | 25393 | 474 |
| 1024 | 44205 | 40706 | 2058 | 103345 | 99982 | 1808 |
| 2048 | 180573 | 169319 | 8235 | 425631 | 414731 | 7407 |

Total includes appending, clock reads and dropping the rows. The scan
checks every endpoint and length. That scan alone is quadratic. Through
2,048 tokens it visits 2,098,176 endpoints and gives checksum 16,711,764.
All 60 checksums matched the sum of each follower's expected length times
its number of appearances, including the single-token control and both
modes. The prepare and read times also approximately quadruple with
doubling length. The graph cost remains open.

### Reverse links and region compaction

The working graph now stores each reverse list on its destination node.
This removes the second lookup by node ID and the separate reverse map.
A write still indexes every link, including repeated roles. Region close
first removes incoming links to outer nodes, drops the inner lists and
installs every retained destination. It then rebuilds incoming links in
the former reindex order. The region test
`reverse_links_survive_nested_forward_links_and_reused_ids` covers a
forward reference, two roles, a self-loop, a discarded source, independent
clone, deletion and reuse of the same IDs. The form relation ID is looked
up once per occurrence walk. No prediction or admission policy changed.

The numbers below are a source comparison during other builds. The former
index is 436885f8, the graph is 38134d9b and the last column uses the
working graph sources of this change. Use the same
`bench/compose/occurrence_space.rs` from 38134d9b for all three, with
`rustc -O` and each release library. Supply `--cfg materialise` for
both graph versions. For each case run all six permutations of the three
binaries as fresh processes under `/usr/bin/time -l`, once per
permutation. Cells give median preparation and read time in microseconds
and median peak process bytes. The full verification scan is timed
separately and excluded from these times.

| Mode | Tokens | Former index | Graph | Graph with node reverse lists |
|---|---:|---:|---:|---:|
| prefix | 256 | 1736 / 3203072 | 4382 / 3497984 | 2618.5 / 3563520 |
| prefix | 512 | 6881.5 / 4096000 | 17965.5 / 4374528 | 10235 / 4456448 |
| prefix | 1024 | 28926.5 / 5349376 | 73103.5 / 5971968 | 42881 / 5644288 |
| prefix | 2048 | 113630.5 / 7733248 | 282645 / 8617984 | 171400 / 8454144 |
| one | 1024 | 67.5 / 4046848 | 153 / 4145152 | 100 / 3981312 |
| one | 4096 | 294.5 / 10149888 | 658.5 / 10256384 | 373 / 9576448 |
| one | 16384 | 1704.5 / 27598848 | 3691.5 / 28704768 | 2207 / 28901376 |

All 126 checksums and endpoint counts matched. Through 2048 the median
verification scan alone took 5807, 5087 and 5095 microseconds respectively.
The graph still took 1.51 times the index's preparation and read time.
Doubling prefix length still approximately quadrupled work. Each node now
carries an empty vector header even when nothing points to it. Peak memory
increased in some cases, including the longest single gap. DB-67 and DB-73
remain open pending cost acceptance, parity and independent review.

### Provenance when alternating checkouts

The build at a596f503 can report the previous checkout's revision when
two worktrees use the same output directory and caller. This occurred
in the existing revision test on the return to the primary worktree.
Watching PWD and the manifest environment variable did not suffice.

Keep one target directory per checkout for qualification. The build
script now watches an output marker relative to the active package
when its output sits in the checkout. An external target has no such
local marker. There the revision check runs on every invocation, with
the cost of extra rebuilds. The marker carries no model data and does
not certify a binary. Check the embedded revision and binary digest
separately. The shared-target regression repeats the full switch with
both source trees already present, then checks a dirty linked worktree.
