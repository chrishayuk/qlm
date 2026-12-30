"""Learning, separate from inference: statistics, EM, convex fits and local credit through at most one frozen
stage.

- the readout's forward map, objective and gradient, for checking a fit: ``linear_logits``, ``linear_log_probs``,
  ``linear_nll_grad``, ``linear_nll_grad_l2``;
- static word embeddings from corpus statistics: ``embed_ppmi`` (PPMI over positional contexts) and ``embed_svd``
  (its ``U * sqrt(S)`` embedding by a deterministic truncated SVD under a declared budget);
- least-squares relevance (the base model's addressing tables, closed form): ``relevance_inputs`` (ein, eq1),
  ``relevance_baseline_map`` (A) and ``relevance_fit`` (M and the band biases).
"""
from ._engine import (embed_ppmi, embed_svd, relevance_baseline_map, relevance_fit, relevance_inputs,  # noqa: F401
                      linear_log_probs, linear_logits, linear_nll_grad,
                      linear_nll_grad_l2)

__all__ = [
    "linear_logits", "linear_log_probs", "linear_nll_grad", "linear_nll_grad_l2",
           "embed_ppmi", "embed_svd", "relevance_inputs", "relevance_baseline_map",
           "relevance_fit"]
