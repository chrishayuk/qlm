# Scientific archive

The [integration review](integration.md) records responsibilities, line counts and tests. The [51-group Runtime restoration backlog](runtime-parity.md) tracks historical workflows alongside the separate [Workbench audit](workbench/workbench-acceptance.md). This directory identifies historical evidence. Run historical checkpoints only with their own archived revision in an isolated checkout. The active runtime contains no historical loader.

- [Final historical implementation](https://github.com/chrishayuk/qlm/tree/legacy/qlm-final) at `aac28890ae3bc833c07106b542d14efa2d90c629`. It includes the learner, graph engine, specialized reads, benchmarks, fixtures, release tests and former governance.
- [Qualified baseline](https://github.com/chrishayuk/qlm/tree/baseline/foundation-1a-2026-12-30) at `c4333566`. Use its [release reproduction instructions](https://github.com/chrishayuk/qlm/blob/baseline/foundation-1a-2026-12-30/tests/release/README.md) with the matching qualification archive.
- [Historical B2Y source](https://github.com/chrishayuk/qlm/tree/archive/model/del3-b2y) at `fcfcf2c0`, checkpoint `08a5777f4afab51d43a1bb564899469847040d88893584e5b70235fb76681229`. The separate research branch `research/foundation-trust-20261230` at `9e04a55d` records source recovery, replay, controls and full measurements in `spikes/studies/context`.
- [Disposition inventory](inventory.md), [qualification](qualification.json), [cross-scoring](b2y.json) and [contextual selection](selection.json).

## B2Y reconciliation

The 430-story development benchmark was recovered from the delivery filter, tokenized text, original story IDs and vocabulary. Its original population NPZ had been removed. All 85,404 known scores from the original checkpoint matched the archived December 19 position scores exactly. The result was 11.494392 including 6,298 sentence ends and 13.904371 on the other known tokens. The separate rolling benchmark reproduced all 320 archived story records at 22.411216 per whitespace word, with punctuation, spelling and end events charged. Its 231 no-copy stories scored 21.538412.

With B2Y segmentation and vocabulary supplied, the same frozen Foundation relationships were applied to re-observed 10k text. Excluding sentence starts, unknown and end markers gives the following paired lexical losses expressed as perplexity. Historical training exposure differs, and the historical model allocates mass to spelling. Treat these as a transfer diagnostic.

Panel | Shared known positions | B2Y | Foundation
---|---:|---:|---:
430 | 72,844 | 14.19 | 38.50
320 | 60,828 | 11.96 | 28.57
Current 100 | 18,568 | 9.26 | 19.84

The gap is concentrated on unfamiliar four-token sequences. A separate historical intervention on 142 development stories attributed 0.712 bits to exact mixture weight with the filter still present. No single component is established as the cause of the gap here.

## Custody

The owner's `qualify` archive contains baseline runs, the fixed TinyStories lineage, kept model revisions and publication packs. `qlm-model-history` contains the archived weights and engines. `qlm-archive` contains older experimental records and `qlm-maths/maths` holds the separate maths controls. These local collections are external to this repository. Verify their own checksum manifests before use. Do not fit on evaluation or replay material.

The integration audit verified 1,055 manifest entries in 23 sets, including the stand-in and trained NR7 as distinct artifacts. Twenty additional logs, scripts and records outside those lists have a separate local checksum inventory. Their hashes establish the present contents only. A further 12,975 temporary research outputs from UG, UG2 and UG3 were copied and checked under `qualify/legacy-20261230`. That directory holds the manifest reports, study models, populations, original B2Y replay and output digests. The private preservation set pairs a 1,069-file model-history mirror with a checksummed archive of 14,344 files, including those research outputs, historical controls and a bundle of four research branches. The bundle requires the final historical tag. Saved revision packs live in the model mirror and are matched by digest. The set covers selected scientific records and excludes the full build and scratch trees. Verify the private recovery instructions and checksums before reuse.

The [Workbench acceptance register](workbench/workbench-acceptance.md) and [product audit](workbench/workbench-product-audit.md) record the historical workflows and gaps. The current [Workbench guide](../workbench.md) describes what is available today.
