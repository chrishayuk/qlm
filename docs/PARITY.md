# Parity contract

**Publication note.** The `q-lm` reference revisions cited below (`5d9d1ec`, `ed18725`,
and the `research_revision` recorded in each trace) are not yet published in `chrishayuk/q-lm`. Until they are,
these checks can be run only where that repository's local history exists. The results are
recorded here and in the traces.

The engine is bit-identical to the Python reference **in its deterministic mode**:

- reference: `chrishayuk/q-lm` at commit `ed18725` (first established at `5d9d1ec`; `ed18725` adds the empty-graph guard), file `v4/wgraph.py`;
- with `wgraph.TIE = "node"`: equal addressing scores at the 64-node cut are ordered by
  node index.

It is **not** claimed to be bit-identical to every historical Python run. Those used
`TIE = "insertion"` (the default), which orders ties by CPython set iteration. That order
can differ whenever more than 64 nodes score, with ties at the cut. Results computed
before this contract (WORKING-GRAPH-001 to 003) used the insertion rule.

## What is checked (`make parity`, `python/tests/test_parity.py`)

On TinyStories at 10,000 training sentences (research repo `data-ts`):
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

## The HMM (`qlm-train`, `python/tests/test_hmm_parity.py`)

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
