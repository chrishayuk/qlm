# Architecture

```mermaid
flowchart TD
 W[Workbench] --> C[CLI or local service]
 P[Python and notebooks] --> A[qlm-api]
 C --> A
 A --> F[qlm-foundation]
 F --> X[qlm-lexical]
 X --> K[Knotrail Core]
 X --> L[Knotrail Learn]
 F --> K
 F -->|pinned reopen and paired qualification| L[Knotrail Learn]
 L --> K
 K --> R[Ordered graph revisions]
```

Knotrail 0.11.0 owns graph identity, ordered relationships, indexes and durable revision commits. Foundation consumes the released library with `sqlite` enabled and the experimental `dense` feature off, so files keep the 0.10 form. It uses ordered2 repositories and graph reads, and the public postings collection for temporary occurrence lookup. The lexical model reads its spans with one ordered `Graph::visit`. It opens with `Verify::OnRead`, so peak memory at open is the predictor's own, and `verify` loads with `Verify::Now`. No SQL, graph journal, custom revision store or historical loader is required in QLM.

Knotrail Learn 0.1.2 reopens an exact revision and measures paired observations. Foundation and the Lexical crate depend on Learn with default features disabled. Learn uses the same Core 0.11.0 with ordered2. Foundation supplies the verified store and retains native head reads and publication. Runtime validates report fingerprints, vocabulary, coverage and case identity before passing ordered observations to Foundation. Foundation passes negative target bits to `qualify_scores` and optional integer hits to `qualify`. An absent score stays absent. Public loss deltas retain their original sign. Learning curves use the same paired measurement without building a second per-position report.

QLM still chooses the language-specific scoring rules, full top-one credit, discovery budgets, thresholds and promotion policy. A score comparison does not establish training lineage. Learn's controlled omission experiment requires a discovery source that can be withheld while preserving execution. Production Foundation does not offer that intervention. Joint execution withdrawal is a different experiment.

## Default Foundation

Foundation owns observation encoding, address discovery, allocation, qualification, derived numerical computation, generation and scoring. A pinned graph read constructs an executable plan and a disposable prepared view. Each story has its own ordered graph address. Native typed properties preserve program fields, evidence, weights and decisions. Reopening validates the [execution plan](model.md), resolves qualification, promotion and standing, and reconstructs each program and its allocation from graph records. The prepared view may be discarded. Inspection reports are outputs and cannot select computations at reopen. The compute session partition experiments remain research.

## Lexical candidate

The Lexical Acquisition programme owns `qlm-lexical`. Foundation selects its pinned lifecycle and compares complete stories. Lexical owns the lossless observation representation, span lookup, evidence, open spelling, proposals and their probabilities. It uses Core for ordered revisions and Learn for exact reopening and independent remeasurement of a chosen span. The current Learn release provides measurements. QLM still supplies the selection rule and its execution semantics.

A revision uses one Core repository. Each Story holds literal text. The [native span graph](../scripts/qualify/native-lexical/README.md) supplies the next-event counts, contribution roles and independent standing used to prepare the suffix predictor. An explicit verification replays the observations and reports any difference from that graph. Opening alone takes the stored evidence as stated. Multiple withdrawals survive append. Occurrences combine a revision, story ordinal and byte range. A content digest alone cannot distinguish repeated occurrences.

**Word sources.** The historical word lookups and the prompt repetition vote are five named sources in the graph. Each has a definition, measured evidence and standing, and can be withdrawn and restored independently with an unaffected control. Withdrawing a suffix can still leave the same answer available through a word source, and the reverse.

**Remaining authority gap.** The sources are supplied, not selected: the link from each to the predictor says `Supplied`. Their evidence is measured in the word estimate alone and does not gate them. Under v6 each word context reached at least twice is a node with its own counts, and opening reads no story text to predict. The owner's chosen next step is for Foundation's learned address plan to take the place of the supplied history sources, so that which earlier positions count is acquired and qualified. On four natural 1,000-story fits the default learner's plan already names the same three contexts, so the first step there is to record each history source as acquired from a pinned plan. See the [measurement](lexical-qualification.md#v4-the-default-learners-plan-names-the-same-word-contexts).

**Lexical format v4.** The predictor declares the fourth-occurrence inventory order, the passing-suffix comparator and the word sources through its version, and every supplied rule parameter as a property. Reopening checks the version and bounds the parameters before projecting the inventory. Pin experiments to their original engine and repository. The default Foundation format has a separate lifecycle.

**Scale regression.** A fit still stages a complete graph in Core. See [bulk publication and measured costs](../scripts/qualify/native-lexical/BULK.md) before choosing an input size.

The candidate tests whether useful units can overlap. It replaces compulsory output vocabulary lookup within this experiment. The [executable controls](tokenization.md) include a negative spelling example, a measured withdrawal and complete restoration. Integration into general model commands requires a separate review of combined acquisition, revision safety, end-to-end generation and resource budgets. The synthetic lab remains isolated until then.

## Interfaces

Runtime owns the sole application facade, request validation, transport, lifecycle orchestration, benchmark invocation and telemetry. Workbench owns interaction, notebooks and display. A consumer can order the supplied results for presentation. It cannot replace a missing score, rerun a private model or manufacture support.

[Principles](architecture/principles.md) · [Model](model.md) · [Known limits](roadmap.md)
