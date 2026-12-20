# Readout

The readout expresses the state as language: a next-token distribution and, from it, generated text.

| part | what | where |
|---|---|---|
| linear-softmax readout | softmax over a penalised, soft-tied log-linear map of the state's reads | `qlm_block::readout` |
| one state (a generation step) | the same product without repacking the weights, bit for bit on aarch64; the matrix library is kept for batches, for other processors and as the test's reference | `readout/linear/row.rs` |
| statistical components | exact-context memory (KN5), story evidence, read distributions, combined log-linearly | `qlm_block::exact`, `mix`, `story` |
| expression of computed values | a result node's value rendered as tokens | `qlm_block::quantity::express` |
| open vocabulary | spelling of words outside the vocabulary (character n-gram, copy) | `qlm_block::spell` |

**Weighted selection.** Every read's open test, mixture, commit and expiry is decided by one contract,
`qlm_block::cycle::selection` ([selection.md](selection.md)). Beneath it (`qlm_block::select`):
- A weight is fixed (supplied or fitted elsewhere) or counted. There is no weight type yet (an unused
  `select::Weight` was removed, 2026-12-08): what the stages share today is the estimator below.
- `select::rate` and `select::backoff` are the one counted estimator that the slot read, the counted gate and the
  numeric stage share.
- The mixtures are `mix::linear` and `mix::log_linear`.

**Target.**
- The readout is a log-linear combination of **reads of the final working-graph state**.
- Mixtures and gates become one **weighted-selection** contract, with weights that are fixed, counted or EM-fitted.
- The seven current gate mechanisms are transitional ([status.md](status.md)).

**Rule.** The readout says what the state holds. It does not compute. A value the model says must be a node it wrote.
