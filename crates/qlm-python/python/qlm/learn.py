"""Learning, separate from inference: statistics, EM, convex fits and local credit through at most one frozen
stage.

- the readout's objective and gradients (the penalised log-linear fit): ``linear_logits``, ``linear_log_probs``,
  ``linear_nll``, ``linear_nll_grad``, ``linear_nll_grad_l2``, ``linear_nll_grad_input``,
  ``linear_grouped_nll_grad_l2``, ``linear_grouped_tied_nll_grad``;
- attention credit through the frozen readout: ``AttentionStep``, ``attn_queries``;
- read credit: ``ReadPlan`` (further heads), ``ReadGraph`` (value learning by graph walk);
- the interaction block and the story read, with their credit: ``Interaction``, ``StoryRead``,
  ``StoryCandidates``;
- EM: ``Hmm`` (Baum-Welch over contextual roles);
- counting: ``count_lift`` (a working-graph lift table from stories) and ``ExactMemory`` (the exact-context memory: discounted
  continuation counts of order 1..N over a token stream, the counts a composed session's exact read mixes log-linearly
  with the base model; format 3 admits it as a native read);
- static word embeddings from corpus statistics: ``embed_ppmi`` (PPMI over positional contexts) and ``embed_svd``
  (its ``U * sqrt(S)`` embedding by a deterministic truncated SVD under a declared budget);
- least-squares relevance (the base model's addressing tables, closed form): ``relevance_inputs`` (ein, eq1),
  ``relevance_baseline_map`` (A) and ``relevance_fit`` (M and the band biases).
"""
from ._engine import (  # noqa: F401
    CorpusError,
    CorpusIoError,
    DigestMismatch,
    InvalidManifest,
    InvalidCorpusText,
    StoryAlignmentError,
    InvalidStoryId,
    StoryOrderError,
    StoryOverlap,
    EmptyCorpus,
    MissingUnknown,
    CorpusLimit,
    CorpusCancelled,
)
from ._engine import (readout_corpus, exact_corpus, native_readout, native_mixture, AttentionStep, ExactMemory, Hmm, Interaction, ReadGraph, ReadPlan, StoryCandidates, StoryRead,  # noqa: F401
                      attn_queries, count_lift, embed_ppmi, embed_svd, relevance_baseline_map, relevance_fit, relevance_inputs, linear_grouped_nll_grad_l2, linear_grouped_tied_nll_grad,
                      linear_log_probs, linear_logits, linear_nll, linear_nll_grad, linear_nll_grad_input,
                      linear_nll_grad_l2)

__all__ = [
    "CorpusError",
    "CorpusIoError",
    "DigestMismatch",
    "InvalidManifest",
    "InvalidCorpusText",
    "StoryAlignmentError",
    "InvalidStoryId",
    "StoryOrderError",
    "StoryOverlap",
    "EmptyCorpus",
    "MissingUnknown",
    "CorpusLimit",
    "CorpusCancelled",
    "readout_corpus", "exact_corpus", "native_readout", "native_mixture", "linear_logits", "linear_log_probs", "linear_nll", "linear_nll_grad", "linear_nll_grad_l2",
           "linear_nll_grad_input", "linear_grouped_nll_grad_l2", "linear_grouped_tied_nll_grad",
           "AttentionStep", "attn_queries", "ReadPlan", "ReadGraph", "Interaction", "StoryRead",
           "StoryCandidates", "Hmm", "count_lift", "ExactMemory", "embed_ppmi", "embed_svd", "relevance_inputs", "relevance_baseline_map",
           "relevance_fit"]
