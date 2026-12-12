# Parity contract

**Publication note.** The `q-lm` reference revisions cited below (`5d9d1ec`, `ed18725`,
`b94e7c5`, and the `research_revision` recorded in each trace) are published in
`chrishayuk/q-lm`.

The engine is bit-identical to the Python reference **in its deterministic mode**:

- reference: `chrishayuk/q-lm` at commit `ed18725` (first established at `5d9d1ec`; `ed18725` adds the empty-graph guard), file `v4/wgraph.py`;
- with `wgraph.TIE = "node"`: equal addressing scores at the 64-node cut are ordered by
  node index.

It is **not** claimed to be bit-identical to every historical Python run. Those used
`TIE = "insertion"` (the default), which orders ties by CPython set iteration. That order
can differ whenever more than 64 nodes score, with ties at the cut. Results computed
before this contract (WORKING-GRAPH-001 to 003) used the insertion rule.

## What is checked (`make parity`, `python/tests/test_parity.py`)

On TinyStories at 10,000 training sentences (research repo `data/ts`):
- lift tables (`count_lift`): identical keys, key order and values, after 0, 1 and 2
  passes (including counting through written features);
- for 30 held-out stories, every token's probability and every node's written features
  and discarded mass, for:
  - 1 pass with successor values (final read-out);
  - 1 pass with word values (identity read-out);
  - 2 passes with revision (final read-out);
  - 2 passes with revision (accumulated read-out);
  - 2 passes, frozen;
  - 3 passes.

The result at the commit that introduced this contract: all identical (worst relative
difference 0.0).

## Where the engine differs deliberately

- `count_lift(..., parallel=True)` merges per-story counts in story order. It is
  deterministic and has the reference's key order, but its sums are grouped by story, so
  values may differ in the last bits. The tolerance checked is 1e-12; on 300 TinyStories
  stories the difference was 0.0.
- Parallel story scoring (`Program.story_probs`) is identical to sequential: each story is
  computed exactly as alone.

## Numerical rules followed for identity

- Insertion-ordered maps wherever order reaches a sum or a tie.
- CPython 3.12's compensated `sum()` (Neumaier) where the reference calls `sum()`; plain
  addition where it uses `+=`.
- Stable sorts where the reference sorts.
- f64 throughout.

## The HMM (`qlm_block::hmm`, `python/tests/test_hmm_parity.py`)

Reference: `chrishayuk/q-lm` `v5/hmm.py`. The reference uses numpy's matrix products, whose
summation order is BLAS's, so parity is **to a tolerance, not bit-identity**: 1e-12
relative.

Checked on TinyStories at 10,000 sentences, K = 257 states:
- one Baum-Welch iteration on 1,000 sentences: transitions, emissions and start
  distribution;
- the forward pass on 200 development sentences: token probabilities and role posteriors;
- a full distribution sums to 1.

At the commit that introduced it, the worst relative difference was 9.9e-13.

The parallel E-step merges per-chunk counts in chunk order, in bounded groups. The result is
deterministic for a given chunk size. Different chunk sizes group the sums differently.

## The embedding-native block (`qlm-block`, `python/tests/test_block_parity.py`)

**Reference.** `chrishayuk/q-lm` at commit `b94e7c5`: `v6/fblock.py` (the
block as fitted) and `v6/t2r1.py` (matched slots, same-slot counterfactuals). The test runs those files' own definitions, so it checks
the functions the experiments use.

**Method.**
- The block is fitted with a small readout (`--ml-sents 300`), since parity does not need a
  good model.
- It is saved with `v6/ckpt.py` and loaded by `qlm.BlockModel`, which also checks the
  checkpoint format and its verification end to end.
- 150 development sentences (dev 1000-1149), TinyStories at 10,000 training sentences.

**Exact (must be identical):**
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
- dense node features against a seeded synthetic reference (`crates/qlm-wgraph/tests/dense.rs`,
  `python/tests/test_dense.py`): `architecture/state.md`;
- the graph read path against the array path, bit for bit (`crates/qlm-block/tests/token_graph.rs`,
  `crates/qlm-block/tests/graph_reads.rs`, `python/tests/test_token_graph.py`): `architecture/state.md`;
- one state times the readout against the matrix library, bit for bit on aarch64 (`crates/qlm-block/src/readout/linear/row.rs`);
- a story session under an admission policy against the separate sessions it replaces, bit for bit
  (`crates/qlm-block/tests/admission.rs`);
- recorded reads against ablated sessions to 1e-12 (`architecture/status.md`, R16);
- sessions after random pushes, refusals, reads, regions and resets against a clean run
  (`crates/qlm-block/tests/session_sequences.rs`);
- checkpoint sections and composed checkpoints against the research-built compositions (`make parity-sections`,
  `make parity-checkpoint`): `SECTIONS.md`.
