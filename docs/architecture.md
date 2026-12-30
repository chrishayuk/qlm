# Architecture

```mermaid
flowchart TD
 W[Workbench] --> C[CLI or local service]
 P[Python and notebooks] --> A[qlm-api]
 C --> A
 A --> F[qlm-foundation]
 F --> K[Knotrail]
 K --> R[Ordered graph revisions]
```

Knotrail 0.10.2 owns graph identity, ordered relationships, indexes and durable revision commits. Foundation consumes the released library with `sqlite` enabled. It uses ordered2 repositories and graph reads, and the public postings collection for temporary occurrence lookup. No SQL, graph journal, custom revision store or historical loader is required in QLM.

Foundation owns observation encoding, address discovery, allocation, qualification, derived numerical computation, generation and scoring. A pinned graph read constructs an executable plan and a disposable prepared view. Ordered observation blocks remain authoritative. Reopening validates dependency links and reconstructs each program from graph definitions. The compute session partition experiments remain research.

Runtime owns the sole application facade, request validation, transport, lifecycle orchestration, benchmark invocation and telemetry. Workbench owns interaction, notebooks and display. A consumer can order the supplied results for presentation. It cannot replace a missing score, rerun a private model or manufacture support.

[Principles](architecture/principles.md) · [Model](model.md) · [Known limits](roadmap.md)
