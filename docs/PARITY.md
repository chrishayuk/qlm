# Parity contract

**Publication note.** The `q-lm` reference revisions cited below are published in `chrishayuk/q-lm`.

The working graph's lift prototype (`v4/wgraph.py`) left the engine on 29 December 2026. Revision `4e8b2ec7` still
holds it with its parity test.

## The embedding-native block (`qlm-block`, until 30 December 2026)

This comparison ran as `python/tests/test_block_parity.py`, last at revision `0979580a`. It wrote its models with the
research code's checkpoint writer, which no engine command opens any more, and left with it. What it measured is below.
It was the only comparison of the base block with an independent implementation. What checks the block now is Rust of
this repository: `crates/qlm-block/tests/common/array_reader.rs` computes addressing, selection and the read again from
the learned arrays, `tests/softmax.rs` and `tests/values_table.rs` cover weights and values, and `tests/release/frozen.py`
replays 1,000 recorded answers. The memory, the logits and the counterfactuals are no longer compared with other code.

**Reference.** `chrishayuk/q-lm` at commit `b94e7c5`: `v6/fblock.py` (the
block as fitted) and `v6/t2r1.py` (matched slots, same-slot counterfactuals). The test ran those files' own definitions, so it checked
the functions the experiments used.

**Method.**
- The block was fitted with a small readout (`--ml-sents 300`), since parity does not need a
  good model.
- It was saved with `v6/ckpt.py` and loaded by `qlm.block.BlockModel`, which also checked the
  checkpoint format and its verification end to end.
- 150 development sentences (dev 1000-1149), TinyStories at 10,000 training sentences.

**Exact (had to be identical):**
- read routes: the same nodes in the same order;
- memory selections: the same keys in the same order;
- matched-slot routes under a perturbed relevance;
- the candidate set of every same-slot counterfactual.

**To tolerance:** route weights, states, memory weights, logits, log-probabilities, matched-slot
log-probabilities, same-slot counterfactuals (8,592 checked), single-slot replay against an
explicit re-run, summed evaluation, and the readout objective and gradient against
fblock's `nll`.
- The tolerance is 1e-12 relative.
- For values that pass through the memory (F2/F3), the reference's own error is measured: its
  distances |u|² − 2u·k + |k|² cancel, and 1/tau amplifies the cancellation. The floor is
  the reference's logits against an exact (u − k)² evaluation of the same memory. Those values
  may differ by max(1e-12, 10 × floor).
- This allowance was added after a first run in which F3's memory-dependent values reached
  1.1-3.7e-12. The floor measurement then showed that the reference itself is accurate only
  to 4.3e-12 there.

**Results:**

| quantity | F1 | F3 |
|---|---:|---:|
| route, memory-key and candidate mismatches | 0 | 0 |
| route weights | 4.7e-17 | 4.7e-17 |
| states | 4.7e-17 | 9.3e-14 |
| memory weights | — | 6.9e-13 |
| logits | 1.8e-14 | 3.7e-12 |
| log-probabilities | 3.4e-13 | 1.1e-12 |
| matched-slot log-probabilities | 2.9e-13 | 1.1e-12 |
| same-slot counterfactuals | 3.2e-13 | 1.9e-12 |
| replay against a re-run | 2.1e-13 | 1.1e-12 |
| summed evaluation (nats) | 1.2e-15 | 6.1e-16 |
| readout objective / gradient | 1.8e-15 / 3.7e-14 | 1.3e-15 / 6.1e-14 |
| the reference's own floor (memory logits) | — | 4.3e-12 |
| sparse against dense embeddings | 0.0 | 0.0 |

## Further parity suites

Mechanisms ported later carry their own parity tests; their results are stated where each mechanism is documented:
- program execution against the Python-induced rule sets and acquired programs: `crates/qlm-program/README.md`;
- effects, application and acquisition, against MID-SEM-001 (`crates/qlm-block/tests/effects_parity.rs`,
  `crates/qlm-synth/tests/effect_acquire_parity.rs`, `python/tests/test_effects.py`): `architecture/effects.md`;
- dense node features against a seeded synthetic reference (`crates/qlm-block/tests/state/dense.rs`): `architecture/state.md`;
- a session's reads against a reader of the same words as an array, bit for bit. The reader scores for itself, and shares the memory and the readout (`crates/qlm-block/tests/token_graph.rs`,
  whose reference is `tests/common/array_reader.rs`,
  `crates/qlm-block/tests/graph_reads.rs`): `architecture/state.md`;
- one state times the readout against the matrix library, bit for bit on aarch64 (`crates/qlm-block/src/readout/linear/row.rs`);
- recorded reads against ablated sessions to 1e-12 (`architecture/status.md`, R16);
- sessions after random pushes, refusals, reads, regions and resets against a clean run
  (`crates/qlm-block/tests/session_sequences.rs`);
- checkpoint sections and composed checkpoints against the research-built compositions, at revision `4e8b2ec7` only: this
  engine cannot open their checkpoints.
