"""Representation, addressing and readout of the embedding-native block (``qlm-block``), one call at a time, and
saved models.

- the model and its sessions: ``BlockModel``, ``Session`` (incremental), ``StorySession``;
- features for acquisition on a frozen model: ``BlockModel.story_features`` (a ``StoryFeatures`` stream of bounded
  batches: every position's state and its separate reads); ``StorySession.inspect`` (one position, with its addressing);
- saved models: ``SavedModel(place)`` (a revision opened and verified once: its base, parts, text layer and provenance);
- text: ``TextLayer`` (the model's text layer "sentences/1": words, encode, decode, over a closed vocabulary or
  one opened by a spell part);
- the whole composition of a model: ``Composition``, and its documents, ``ComposedSession``
  (``qlm.Model.session`` wraps one);
- ``MissingDerivationPolicy`` when a numeric session requires templates absent from the model;
- the block's steps (``qlm.Model`` composes them into the forward pass): ``embedding``, ``address_vectors``,
  ``band``, ``content_scores``, ``distance_scores``, ``query_distance_scores``, ``weigh``, ``read``, ``logits``,
  ``nearest``, ``explain`` and ``logit_parts``.

``qlm.Model`` (stable) is the text-in, words-out wrapper over these.
"""
from ._engine import (BlockModel, ComposedSession, Composition, SavedModel, Session,  # noqa: F401
                      StoryFeatures, StorySession, address_vectors, band,
                      content_scores, distance_scores, embedding, explain, logit_parts, logits,
                      nearest, query_distance_scores, read, weigh,
                      TextLayer, UnsupportedCharacter, MissingDerivationPolicy)

__all__ = ["BlockModel", "Session", "StorySession", "StoryFeatures", "SavedModel",
           "Composition", "ComposedSession",
           "TextLayer", "UnsupportedCharacter", "MissingDerivationPolicy",
           "embedding", "address_vectors", "band", "content_scores", "distance_scores", "query_distance_scores",
           "weigh", "read", "logits", "nearest", "explain", "logit_parts"]
