"""Learning, separate from inference: statistics, EM, convex fits and local credit through at most one frozen
stage.

- the readout's forward map, objective and gradient, for checking a fit: ``linear_logits``, ``linear_log_probs``,
  ``linear_nll_grad``, ``linear_nll_grad_l2``;
- counting: ``ExactMemory`` (the exact-context memory: discounted
  continuation counts of order 1..N over a token stream, the counts a composed session's exact read mixes log-linearly
  with the base model; format 3 admits it as a native read);
- static word embeddings from corpus statistics: ``embed_ppmi`` (PPMI over positional contexts) and ``embed_svd``
  (its ``U * sqrt(S)`` embedding by a deterministic truncated SVD under a declared budget);
- least-squares relevance (the base model's addressing tables, closed form): ``relevance_inputs`` (ein, eq1),
  ``relevance_baseline_map`` (A) and ``relevance_fit`` (M and the band biases).
"""
from ._engine import (native_readout, native_mixture, ExactMemory,  # noqa: F401
                      embed_ppmi, embed_svd, relevance_baseline_map, relevance_fit, relevance_inputs,
                      linear_log_probs, linear_logits, linear_nll_grad,
                      linear_nll_grad_l2)

__all__ = [
    "native_readout", "native_mixture", "linear_logits", "linear_log_probs", "linear_nll_grad", "linear_nll_grad_l2",
           "ExactMemory", "embed_ppmi", "embed_svd", "relevance_inputs", "relevance_baseline_map",
           "relevance_fit"]
