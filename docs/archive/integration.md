# Foundation integration review

This candidate replaces the learner at [legacy/qlm-final](https://github.com/chrishayuk/qlm/tree/legacy/qlm-final). It has no legacy mode. The qualified historical baseline and scientific records are described in the [archive](README.md). Release and deployment jobs have been removed. Package checks run on pull requests with read-only repository permissions. No release tag belongs to this review.

## Responsibility and size

The former block combined language learning, a working graph, many readers, fitted weights and model formats. Separate crates held arithmetic, program execution and synthesis. The new workspace has one learner. Foundation reads and publishes ordered Knotrail revisions. The public Rust facade exposes Foundation to command-line, service and Python clients. Workbench uses the command line and RPC. No application graph database, second prediction path or Learn abstraction is required.

Crate | Previous | Proposed
---|---:|---:
qlm-block | 55,113 | 0
qlm-alu | 672 | 0
qlm-program | 4,214 | 0
qlm-synth | 3,753 | 0
qlm-foundation | 0 | 1,339
qlm-api | 604 | 744
qlm-cli | 1,056 | 319
qlm-python | 4,036 | 52
qlm-server | 380 | 130
Total | 69,828 | 2,584

Four crates leave, one enters and four retain their interface responsibilities. The net difference is 67,244 production Rust lines (96.3%). [Counting script](../../scripts/count.py) follows the historical handover. Run `python3 scripts/count.py` at this revision and pass the root of a checkout of the historical tag as its optional argument. It counts nonblank lines outside line comments in crate source files, excluding designated test files and inline test tails. This excludes build scripts, examples, Python, Swift, fixtures, dependencies and documentation. It measures scope. The two implementations have substantially different capabilities.

## Which checks changed

The [inventory](inventory.md) classifies 133 documents, fixtures and engineering controls. The previous voting process, constitutional checks, review scripts, mandatory approval order, thirteen-question template, retirement panels and migration obligations no longer govern changes. The new [engineering rules](../../AGENTS.md) specify ownership and measurable contracts.

- Old working-graph, numeric, slot, spelling, exact-memory, arithmetic, synthesis, legacy checkpoint and model-parity tests remain with their respective historical code. Old node-ID normalization and instruction-cost scripts depended on removed commands. Reproduction uses the tag.
- Keep Rust formatting, Clippy, tests, the released Knotrail boundary and a Rust-only lifecycle check. Dependency tests reject a private learner or storage dependency in a client. A metadata check cannot detect arbitrary prediction logic in a UI. Public replay, code review and intervention tests complement it.
- Compare prepared and linear rows and ordered evidence, including multi-line input. Exercise stale writers, cancellation, withdrawal, exact restoration, cold reopen, continued training and independent parent access.
- Compare wheel, CLI, HTTP and RPC on the synthetic lesson. Run Swift package checks, three notebooks and the [documentation examples](../../scripts/verify_docs.py). Run the [two scientific panels](../benchmarks.md) separately on the fixed external corpus. The 75 synthetic target positions test mechanics only.
- Preserve the [case 133 diagnostic](../../scripts/qualify/case133/README.md) for a loss increase hidden by unchanged top-1 accuracy. Model-wide authority and per-use intervention are different experiments.

## Limits of this review

This is a bounded experimental learner. Appends refit, preparation is disposable and retention is limited by explicit input budgets. Cancellation is cooperative. Simultaneous publication, recovery from interrupted writes, Windows durability for companion packs and model sizes beyond 10,000 stories require further qualification. Treat the current model repository as single-writer. The fixed alphabet, validation reuse, limited search and lack of a distinct output for arbitrary unseen names or numbers constrain scientific claims. The [roadmap](../roadmap.md) tracks the outstanding work.
