# Remediation on Knotrail 0.10.1

The register of the programme that began on 29 December 2026: QLM moves to the released Knotrail 0.10.1, and every
mechanism that QLM kept because an earlier Knotrail lacked it is examined again. The
[boundary](knotrail.md) says who owns what, the [inventory](graph-implementations.md) names each graph implementation
and [status.md](status.md) keeps the debt rows. This page records what the programme changed and what it measured.
Renaming, wrapping or moving an implementation does not count as retiring it.

## Changes

| ID | Historical mechanism | Source | Why it was kept | Replacement | Blockers | Evidence | Removed | Performance | Status |
|---|---|---|---|---|---|---|---|---|---|
| K-1 | Knotrail pinned to a git revision (0.8.0, da17de7f) | `Cargo.toml` | 0.8.0 was adopted before its release | The crates.io release `=0.10.1`, default features off, and a check in CI | none | Every module that QLM uses has the same bytes in both versions | The git source | none expected | in review |
| K-2 | A walk over every node to find those of one kind, and a hand-kept count of Entities (DB-55) | `qlm-wgraph/src/state.rs`, `qlm-block/src/lexical.rs` | No index existed. The count was added to spare one of the walks | `knotrail::postings::Postings`, keyed by kind and by model object | none | Compared with a scan after 600 random writes, refusals and region closures | The scan, the counter and its restoration on undo | see [Measurements](#measurements) | in review |

## Totals

| Measure | Now |
|---|---:|
| Mechanisms retired | 0 |
| Duplicate authoritative stores removed | 0 |
| Knotrail capabilities adopted | 0 |
| Dependencies removed | 0 |

## Upstream gaps

None recorded yet. An entry names the capability, QLM's use, the workaround, a proposed public API, the debt that it
would retire, and the expected cost in time and memory.
