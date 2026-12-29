"""Representation, addressing and readout of the embedding-native block (``qlm-block``), one call at a time, and
its checkpoints.

- the model and its sessions: ``BlockModel``, ``Session`` (incremental), ``StorySession``;
- features for acquisition on a frozen model: ``BlockModel.story_features`` (a ``StoryFeatures`` stream of bounded
  batches: every position's state and its separate reads); ``StorySession.inspect`` (one position, with its addressing);
- checkpoints: ``open_checkpoint`` (the model and its sections in one verified open), ``open_model`` (the same with
  the checkpoint's text layer), ``checkpoint_manifest``, ``CheckpointSections``, ``write_sections``;
- text: ``TextLayer`` (the checkpoint's text layer "sentences/1": words, encode, decode, over a closed vocabulary or
  one opened by a spell section's ``SpellVocab``);
- the whole composition of a checkpoint: ``Composition``, and its documents, ``ComposedSession``
  (``qlm.Model.session`` wraps one);
- ``MissingDerivationPolicy`` when a numeric session requires templates absent from the checkpoint;
- the block's steps (``qlm.Model`` composes them into the forward pass): ``embedding``, ``address_vectors``,
  ``band``, ``content_scores``, ``distance_scores``, ``query_distance_scores``, ``weigh``, ``read``, ``logits``,
  ``nearest``, ``explain`` and ``logit_parts``.

``qlm.Model`` (stable) is the text-in, words-out wrapper over these.
"""
from ._engine import (BlockModel, CheckpointSections, ComposedSession, Composition, Session, SpellVocab,  # noqa: F401
                      StoryFeatures, StorySession, address_vectors, band,
                      checkpoint_manifest, content_scores, distance_scores, embedding, explain, logit_parts, logits,
                      nearest, open_checkpoint, open_model, query_distance_scores, read, weigh,
                      write_sections, TextLayer, UnsupportedCharacter, MissingDerivationPolicy)

__all__ = ["BlockModel", "Session", "StorySession", "StoryFeatures",
           "Composition", "ComposedSession",
           "open_checkpoint", "open_model", "TextLayer", "SpellVocab", "UnsupportedCharacter", "MissingDerivationPolicy",
           "checkpoint_manifest", "CheckpointSections", "write_sections",
           "embedding", "address_vectors", "band", "content_scores", "distance_scores", "query_distance_scores",
           "weigh", "read", "logits", "nearest", "explain", "logit_parts"]
