"""Observability: metrics, watchable run directories and file identity.

- ``Metrics`` and ``Run`` (a run directory that ``python/bin/qlm_watch.py`` follows);
- ``file_sha256`` (the identity checkpoints and dependency manifests record);
- the names of a composed session's graph view and graph edits (``Session.mentions``, ``reads``, ``apply_graph_edit``):
  the typed edit requests (``TokenSet``, ``MentionValue``, ``MentionRepoint``, ``SlotSet``, ``SlotMove``, ``SlotClear``),
  ``GRAPH_VIEW_KEYS`` (the keys of their dicts, by name), ``GRAPH_EDITS_KEY`` (the record's key for the edits),
  ``GRAPH_EDIT_KEYS`` (an edit entry's keys and kinds, by name), ``GRAPH_EDIT_PROVENANCE`` and ``GRAPH_EDIT_MARK`` (the
  attribute every edited node carries: the index of its latest edit), and ``GRAPH_EDIT_HELD_BY_OPEN_READ`` (the text of
  the refusal of an edit of a mention a read depends on) and the exception it raises, ``HeldByOpenRead`` (a ValueError
  with ``mention``, ``goal`` and ``token``; the same edit is accepted once the read no longer holds the mention), and
  the Token edits' refusals (``GraphEditRefused`` and its subclasses).

Traces are the mechanisms' own: ``qlm.graph.Graph.take_trace`` (working-graph passes), ``qlm.block.explain``
(one prediction's account) and the composed session's ``trace`` (each value the numeric read emitted).
"""
from ._engine import (  # noqa: F401
    GRAPH_EDIT_HELD_BY_OPEN_READ, GRAPH_EDIT_KEYS, GRAPH_EDIT_MARK, GRAPH_EDIT_PROVENANCE, GRAPH_EDITS_KEY,
    GRAPH_VIEW_KEYS, EndTokenEdit, GraphEditRefused, HeldByOpenRead, MentionRepoint, MentionValue, Metrics,
    NotATokenNode, RegionOpenEdit, Run, SlotClear, SlotMove, SlotSet, SpelledWordEdit, ContextRowsEdit, GraphEditEndedSession, STORY_INDEX_STORES,
    STORY_TERM_LOOKUP, STORY_TERM_DECAYED, TokenHeldByOpenRead,
    TokenInOpenSentence, TokenMentionsQuantity, TokenOutsideVocabulary, TokenReferenced, TokenSet, file_sha256,
)

__all__ = ["Metrics", "Run", "file_sha256", "GRAPH_VIEW_KEYS", "GRAPH_EDITS_KEY", "GRAPH_EDIT_KEYS",
           "GRAPH_EDIT_PROVENANCE", "GRAPH_EDIT_MARK", "GRAPH_EDIT_HELD_BY_OPEN_READ",
           "HeldByOpenRead", "TokenSet", "MentionValue", "MentionRepoint", "SlotSet", "SlotMove", "SlotClear",
           "GraphEditRefused", "NotATokenNode", "TokenInOpenSentence", "EndTokenEdit",
           "SpelledWordEdit", "TokenOutsideVocabulary", "TokenMentionsQuantity", "RegionOpenEdit", "TokenReferenced",
           "TokenHeldByOpenRead", "ContextRowsEdit", "GraphEditEndedSession", "STORY_INDEX_STORES",
           "STORY_TERM_LOOKUP", "STORY_TERM_DECAYED"]
