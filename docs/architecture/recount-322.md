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

## What the counts mean

* The clipped comparator uses the common solver. Clause and reuse fits share
  their estimate loop. Golden-section search and table bisection still have
  separate loops in `fit/native/scalar.rs`. Count those two alongside value
  fitting, decoder Newton, rule search and inline likelihood normalisation.
* Eight mixture policies remain. Exact memory and the selected read share
  arithmetic but still determine their own evidence. The other six are
  reuse, clause choice, mask evidence, spelling, story correction and the
  evidence read.
* The site ledger matches Stable. The longest-run choice remains an argmax
  through `Selection::strongest` outside `Selection::apply`. Both optional
  `run_limit` fields still permit omission when run evidence is disabled.
  Validation requires a positive limit for active runs and refuses an unused
  limit. The frozen COMPOSE-005 request omits this field.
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

Use separate Cargo target directories for different worktrees and check
the revision in each CLI header. A shared build cache can preserve another
worktree’s revision.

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
