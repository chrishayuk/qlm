# Document reuse in COMPOSE

[PR 291](https://github.com/chrishayuk/qlm/pull/291) at 3bdeae38 is the research reference for the version 2 count-and-recency policy. Its original acceptance bar failed. Preserve its fit, sequence comparator, report and results there. The implementation in [PR 303](https://github.com/chrishayuk/qlm/pull/303) supersedes that draft for integration. Merging the older implementation would replace the policy used to fit the frozen COMPOSE parent.

| Concern | Integrated implementation |
|---|---|
| Token identity and lexical form | The existing lexical writer and logged FormLink edit retain occurrence witnesses. |
| Reuse | Version 3 of occurrence_read fits a gate for the mass assigned to used words and a conditional distribution within that branch. Version 2 used a single global reduction. The two policies are not equivalent. |
| Fitting and reload | `qlm fit` with `"task": "reuse_read"`, fit/reuse/loss.rs, sections/occurrences.rs and tests/reuse_fit.rs cover native Rust acquisition, persistence and replay. |
| Earlier models | Existing rule policies remain admitted. The unmerged v2 research format is not reinterpreted as v3. No fallback predictor is installed. |
| Future producers | The consumer takes relation names as data. Native fitting still takes the clause writer's vocabulary, allowance and length bound. Engine owns removal of this restriction when a second producer supplies those contracts through the same acquisition route and passes edit, reload, refusal and unaffected-row checks. |

## Review controls

A learned selection is invalidated at the pending position when a form changes. A new segmentation may share a prior Clause only when all ordered token witnesses match. Historical selections and explicit interventions remain intact. The evidence report separates proposed scores from the actual selection, including explicit removal and exhausted writes.

The directed order regression swaps allocation within a clause and at the pending end, then breaks the chain. The checkpoint test detaches a boundary, advances, restores it, changes a historical selection and checks every pending score bit. The over-budget test constrains membership edges and verifies the refusal and unchanged distribution.
