# Engine recount for issue 322

This is an implementer inventory. It includes the operator budget change from
#320 at c882c78f and excludes the capability and direction pilots. It uses
the categories in [the guardian review](https://github.com/chrishayuk/qlm/issues/322).
The [independent combined assessment](https://github.com/chrishayuk/qlm/pull/323#issuecomment-7951978029)
reviewed 3964c6f4 on c882c78f. The counts below use its policy and loop definitions.

| Measure | DEL4 Stable e324a565 | 138059bf | 3964c6f4 |
|---|---:|---:|---:|
| Decisions outside Selection::apply, counting distinct policies | 10 | 14 | 14 |
| Optimisation paths outside the shared fitter | 5 | 8 | 6 |
| Copy and reuse mechanisms | 3 | 5 | 5 |
| Read-specific mixture policies | 5 | 8 | 8 |
| Transitional state paths | 8 | 10 | 10 |
| Fit, example and benchmark allowance overrides | — | 5 | 0 |
| Added structural allowances since Stable | 0 | 3 | 0 |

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
  share the ordered extremum in `address::best`, still outside
  `Selection::apply`. Removing a visitor match did not retire an argmax.
  Both optional `run_limit` fields still permit omission for disabled runs.
  Active run evidence requires a positive limit.
* DB-67 replaces the two live prefix comparisons with one derived working
  graph relation in `qlm_wgraph::occurrence`. Each entry names the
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
  editable source links and cannot be edited independently. The graph keeps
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
weights and admission reason. `WeightedPath` already sums routes with the
same endpoint. The view cannot distinguish those routes individually.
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
