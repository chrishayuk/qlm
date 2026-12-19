"""Observability: metrics, watchable run directories and file identity.

- ``Metrics`` and ``Run`` (a run directory that ``python/bin/qlm_watch.py`` follows);
- ``file_sha256`` (the identity checkpoints and dependency manifests record);
- the names of a composed session's graph view and graph edits (``Session.mentions``, ``reads``, ``apply_graph_edit``):
  the typed edit requests (``TokenSet``, ``MentionValue``, ``MentionRepoint``, ``SlotSet``, ``SlotMove``, ``SlotClear``, and ``ControlEdge``, an edge no read addresses, for a control arm),
  ``GRAPH_VIEW_KEYS`` (the keys of their dicts, by name), ``GRAPH_EDITS_KEY`` (the record's key for the edits),
  ``GRAPH_EDIT_KEYS`` (an edit entry's keys and kinds, by name), ``GRAPH_EDIT_PROVENANCE`` and ``GRAPH_EDIT_MARK`` (the
  attribute every edited node carries: the index of its latest edit), and ``GRAPH_EDIT_HELD_BY_OPEN_READ`` (the text of
  the refusal of an edit of a mention a read depends on) and the exception it raises, ``HeldByOpenRead`` (a ValueError
  with ``mention``, ``goal`` and ``token``; the same edit is accepted once the read no longer holds the mention), and
  the Token edits' refusals (``GraphEditRefused`` and its subclasses, among them the reconstruction's,
  ``ReconstructionRefused`` with ``kind`` (one of ``RECONSTRUCTION_REFUSAL_KINDS``) and ``key``, and
  ``StaleNodeId``, ``UnknownEpoch`` and ``UnstampedId``). Node ids are ``StampedNode`` (``node``, ``epoch``: the
  reconstruction epoch it was taken in; ``record()[RECORD_EPOCH]``, absent: 0, is the current one): the session's
  ``mentions()``, ``reads()``, ``graph()`` and refusals hand them out, and a request reads each in its own epoch. A bare
  int is read only at epoch 0.

Traces are the mechanisms' own: ``qlm.graph.Graph.take_trace`` (working-graph passes), ``qlm.block.explain``
(one prediction's account) and the composed session's ``trace`` (each value the numeric read emitted).
"""
from ._engine import (  # noqa: F401
    GRAPH_EDIT_HELD_BY_OPEN_READ,
    GRAPH_EDIT_KEYS,
    GRAPH_EDIT_MARK,
    GRAPH_EDIT_PROVENANCE,
    GRAPH_EDITS_KEY,
    GRAPH_VIEW_KEYS,
    RECONSTRUCTION_REFUSAL_KINDS,
    RECORD_EPOCH,
    STORY_DIAGNOSTICS_KEYS,
    STORY_INDEX_STORES,
    STORY_TERM_DECAYED,
    STORY_TERM_LOOKUP,
    AmbiguousIdentity,
    EndTokenEdit,
    GraphEditRefused,
    HeldByOpenRead,
    MentionRepoint,
    MentionValue,
    Metrics,
    NotATokenNode,
    ReconstructionConflict,
    ReconstructionRefused,
    RegionOpenEdit,
    Run,
    SlotClear,
    ControlEdge,
    SlotMove,
    SlotSet,
    SpelledWordEdit,
    StaleNodeId,
    TokenHeldByOpenRead,
    TokenInOpenSentence,
    TokenMentionsQuantity,
    TokenOutsideVocabulary,
    StampedNode,
    TokenSet,
    UnknownEpoch,
    UnstampedId,
    file_sha256,
)

__all__ = [
    "Metrics", "Run", "file_sha256", "GRAPH_VIEW_KEYS", "GRAPH_EDITS_KEY", "GRAPH_EDIT_KEYS",
    "GRAPH_EDIT_PROVENANCE", "GRAPH_EDIT_MARK", "GRAPH_EDIT_HELD_BY_OPEN_READ",
    "HeldByOpenRead", "TokenSet", "MentionValue", "MentionRepoint", "SlotSet", "SlotMove", "SlotClear", "ControlEdge",
    "GraphEditRefused", "NotATokenNode", "TokenInOpenSentence", "EndTokenEdit",
    "SpelledWordEdit", "TokenOutsideVocabulary", "TokenMentionsQuantity", "RegionOpenEdit",
    "TokenHeldByOpenRead", "StaleNodeId", "UnknownEpoch", "UnstampedId", "StampedNode", "RECORD_EPOCH", "ReconstructionRefused", "ReconstructionConflict",
    "AmbiguousIdentity", "RECONSTRUCTION_REFUSAL_KINDS",
    "STORY_DIAGNOSTICS_KEYS", "STORY_INDEX_STORES", "STORY_TERM_LOOKUP", "STORY_TERM_DECAYED",
]
