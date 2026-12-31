# Public synthetic fixtures

`original-prompts.json` contains the ten toy training stories and eight independent query strings for `token004` at research commit `a498dc74`. The reference was captured by writing its `dist` and `words` byte buffers before their final digest. Neither extraction nor scoring needs a private corpus or tokenizer artifact.

* `original-rows.bin` has 91 consecutive rows, one per prompt prefix from zero through full length including incomplete scalars. Each row has 257 little-endian binary64 probabilities in byte then stop order.
* `original-proposals.bin` contains 36 forms, grouped by prompt. Each entry is a little-endian u32 byte count, UTF-8 bytes, little-endian binary64 conditional probability and little-endian u16 source mask. A zero byte count terminates each group. Bits 0–5 are word, prompt, frequency, utility, longest and joint sources. Bit 7 records a spelling branch. Bit 6 for the external five-gram is excluded.
* `teaching.txt` contains ten original instructional sentences. The permutation experiment reorders their bytes, preserving the histogram.

`tests/conformance.rs` compares every row and offer in cold and warmed order. The earlier digest-only control remains independent. This fixture is tied to the original qualification semantics. A changed decision policy needs a new named reference and an explicit difference report.
