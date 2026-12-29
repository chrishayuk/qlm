"""TRANSITIONAL: the per-mechanism sessions and components that the graph-native convergence will replace.

These are per-mechanism interfaces that predate the shared graph. Most keep private state beside the working graph
(slot and spelling tables). The composed session owns
slot, numeric and spelling transitions on its document graph. Parameter
interfaces remain because some historical checkpoints
are built from them. **New experiments must not add private state alongside them**: new state goes on
the working graph in Rust (``qlm_block::state``).

- slots: ``SlotTables``;
- the open vocabulary: ``SpellVocab``, ``CharNgram``;
- the native composition: ``Composition``, ``ComposedSession``.
"""
from ._engine import CharNgram, ComposedSession, Composition, SlotTables, SpellVocab  # noqa: F401

__all__ = ["SlotTables", "SpellVocab", "CharNgram", "Composition", "ComposedSession"]
