# DEL4-native-1 readiness at 59d2008bbb74ad7a40c9e4a9e6e9f9dd98441d7e

19 December 2026. Hold fitting. No native checkpoint created.

All five Python tests passed. The 1,175-position audit matched the two
acquisition files and their story IDs. The preflight exited 2 with no
signed-off gate reports supplied. The population.json SHA-256 was
7eb4599eaa6d02679255f99f968cbe265b8942745db0e48a965274e68232a41f.

## Engine checks

Ran the following against the fetched main revision in the isolated worktree
with an external target directory and wall limits of 180 and 120 seconds.

    cargo test --locked --offline -p qlm-block --test slot_versions
    cargo test --locked --offline -p qlm-block --test compose_sections slot_edit::

All 5 version tests and 18 selected composed slot tests passed. They cover
dependency pinning, typed refusals, historical edges after reload and the
effect of changing a directed relation. This evidence is scoped to slots.
It does not establish stale-dependent invalidation across all production paths.

In crates/qlm-block/src/compose/numeric.rs the selection still commits a
chosen result. In quantity/scorer/document.rs the sentence subjects remain
strings. In crates/qlm-python/src/sections_write.rs write_sections takes a
base checkpoint. Await the production D1/D2 and quantity paths and the
engine owner's scratch export contract. Recheck all six gates on that revision.

## Delivery cross-check

Ran verify.py in qlm-archive/experiments/DEL4/DEL4-native-1-evaluation.
It verified 201 archived artifacts against pins.json with SHA-256
859f204985b4680d66b681b0847c37501f8183e412c696009d6b725ca9c9268b.
These are historical B2Y results. No fresh inference or sealed evaluation ran.

| Measure | Archived result |
|---|---|
| Arithmetic, sampled | 1,804/2,000 (90.20%). No support here for 90.27%. |
| SVAMP | 47/300 first line, 48/300 numeric rescore |
| Known-word story prediction | 3.522858 bits, perplexity 11.49439, 85,404/85,640 rows |
| Load, net throughput, peak RSS | 1.32 s, 300 words/s, 836,141,056 bytes |
