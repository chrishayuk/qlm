# Engine recount for issue 322

This is an implementer inventory. It includes the operator budget change from
#320 at c882c78f and excludes the capability and direction pilots. It uses
the categories in [the guardian review](https://github.com/chrishayuk/qlm/issues/322).
The independent combined review remains due. No owner decision is implied.

| Measure | DEL4 Stable e324a565 | 138059bf | Combined |
|---|---:|---:|---:|
| Decisions outside Selection::apply, counting distinct policies | 10 | 14 | 14 |
| Optimisation paths outside the shared fitter | 5 | 8 | 4 |
| Copy and reuse mechanisms | 3 | 5 | 5 |
| Operators with their own mixture or reduction | 5 | 8 | 6 |
| Transitional state paths | 8 | 10 | 10 |
| Fit, example and benchmark allowance overrides | — | 5 | 0 |
| Added structural allowances since Stable | 0 | 3 | 0 |

## What the counts mean

* The selected golden-section search, table bisection and clipped comparator
  now use native fitting. The copied clause objective loop was deleted in
  favour of a common chunk reduction with reuse. The four outstanding
  categories from the review are value-table fits, decoder Newton, rule
  search and the inline likelihood. Scalar search retains the original
  evaluations because a bounded monotone slope and a bracketed objective
  have different stopping rules. Only the comparator needs L-BFGS history.
* Exact log-linear combination and the selected reader's global and
  within-group updates now use shared selection arithmetic. Reuse and fixed
  redistribution use one member normalisation. Count reuse as private until
  the odds policy is represented by the common proposal. Count clause choice
  until it also uses that contract. Mask evidence, spelling, story correction
  and evidence read are the other four. Under a stricter count of **policies**
  all eight still exist. Changing where code lives does not retire a decision.
* The matched stretch ending at a witness and a pending position uses one
  bounded traversal. Copy still applies a two-form test to bilinear
  candidates and reuse ranks a variable stretch per form. DB-67 stays open
  until a single graph write serves both reads and can be invalidated and
  replayed. Unknown identities do not match. Equal forms do not establish
  equal referents.
* The session combines maximum working requirements and additive persistent
  node growth. A candidate implements Operator and is excluded from the
  frozen parent's prediction. Other registration sites for a new stage remain.
* The model value executor, enumerators, private document stores, generation
  loops, samplers, supported sections and closed feature sets are unchanged.
  The new code introduces no task or stage. A plain Native 1 checkpoint
  still has no reason to depend on a form edit.

## Reproduction and limits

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
