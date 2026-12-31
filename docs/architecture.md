# Architecture

```mermaid
flowchart TD
 W[Workbench] --> C[CLI or local service]
 P[Python and notebooks] --> A[qlm-api]
 C --> A
 A --> F[qlm-foundation]
 F --> K[Knotrail Core]
 F -->|pinned reopen and paired qualification| L[Knotrail Learn]
 L --> K
 K --> R[Ordered graph revisions]
```

Knotrail 0.10.2 owns graph identity, ordered relationships, indexes and durable revision commits. Foundation consumes the released library with `sqlite` enabled. It uses ordered2 repositories and graph reads, and the public postings collection for temporary occurrence lookup. No SQL, graph journal, custom revision store or historical loader is required in QLM.

Knotrail Learn 0.1.0 reopens an exact revision and measures paired observations. Only Foundation depends on Learn, with default features disabled. Learn uses the same Core 0.10.2 with ordered2. Foundation supplies the verified store and retains native head reads and publication. Runtime validates report fingerprints, vocabulary, coverage and case identity before passing ordered observations to Foundation. Foundation passes negative target bits to `qualify_scores` and optional integer hits to `qualify`. An absent score stays absent. Public loss deltas retain their original sign. Learning curves use the same paired measurement without building a second per-position report.

QLM still chooses the language-specific scoring rules, full top-one credit, discovery budgets, thresholds and promotion policy. A score comparison does not establish training lineage. Learn's controlled omission experiment requires a discovery source that can be withheld while preserving execution. Production Foundation does not offer that intervention. Joint execution withdrawal is a different experiment.

Foundation owns observation encoding, address discovery, allocation, qualification, derived numerical computation, generation and scoring. A pinned graph read constructs an executable plan and a disposable prepared view. Ordered observation blocks remain authoritative. Reopening validates the [execution plan](model.md), resolves qualification, promotion and standing, and reconstructs each program and its allocation from graph records. The prepared view may be discarded. Inspection reports are outputs and cannot select computations at reopen. The compute session partition experiments remain research.

Runtime owns the sole application facade, request validation, transport, lifecycle orchestration, benchmark invocation and telemetry. Workbench owns interaction, notebooks and display. A consumer can order the supplied results for presentation. It cannot replace a missing score, rerun a private model or manufacture support.

[Principles](architecture/principles.md) · [Model](model.md) · [Known limits](roadmap.md)
