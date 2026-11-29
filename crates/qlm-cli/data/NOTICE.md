# wg001-ww.json

Q-LM's WG-001 model for one operation, (w, w): an 8,526-word vocabulary, 256 word classes, unigram
probabilities and the lift table counted by `count_lift` on 300 TinyStories stories (40,182 pairs).
It is the model behind `traces/golden-find-not-read.json`; `qlm trace` reproduces that trace exactly
(`tests/golden.rs`). Exported by `chrishayuk/transformer-series`,
`studies/01-attention/python/export_qlm_model.py`; the SHA-256 of each source data file is inside it.

Derived from **TinyStories** (Eldan & Li, 2023, `roneneldan/TinyStories`), licensed
**CDLA-Sharing-1.0**; this derived data is shared under the same licence, with this attribution.
The code in this crate is Apache-2.0.
