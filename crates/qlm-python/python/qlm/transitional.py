"""TRANSITIONAL: the per-mechanism sessions and components that the graph-native convergence will replace.

These are per-mechanism interfaces that predate the shared graph. Most keep private state beside the working graph
(gates, quantity records, comparison tables). The composed session owns
slot, numeric and spelling transitions on its document graph. Parameter
interfaces remain because some historical checkpoints
are built from them. **New experiments must not add private state alongside them**: new state goes on
the working graph in Rust (``qlm_block::state``).

- slots: ``SlotTables``;
- the open vocabulary: ``SpellVocab``, ``CharNgram``;
- the exact-context memory's mixtures: ``Gate``, ``mix_log_linear``, ``mix_linear`` (the memory itself, ``ExactMemory``,
  is learning: ``qlm.learn.ExactMemory``, since 19 Dec 2026, when format 3 admitted it);
- the native composition: ``Composition``, ``ComposedSession``;
- quantities and derivations: ``QuantityLexicon``, ``quantity_frame``, ``derive``,
  ``Derivations``;
- computation reads: ``CountedGate``, ``Comparison``, ``AnswerTable``, ``compare_equal``, ``compare_member``.

**Test-only** (17 Dec 2026): ``QuantityState``, a frame's quantity state built from its tokens outside any session.
Only one research-parity harness uses it (python/tests/test_compute.py);
python/tests/test_transitional_quarantine.py fails if anything else does. Removal condition: T2 (the scorer's
Document facts come from the graph); the harness then moves to a composed session's read trace. ``derive`` and
``Derivations`` serve the same harness. A checkpoint's own numeric read derives natively in a composed session.
"""
from ._engine import (AnswerTable, CharNgram, Comparison, ComposedSession, Composition, CountedGate,  # noqa: F401
                      Derivations, Gate, QuantityLexicon, QuantityState, SlotTables,
                      SpellVocab, compare_equal, compare_member, derive,
                      mix_linear, mix_log_linear, quantity_frame)

__all__ = ["SlotTables",
           "SpellVocab", "CharNgram",
           "Gate", "mix_log_linear", "mix_linear",
           "Composition", "ComposedSession",
           "QuantityLexicon", "quantity_frame", "QuantityState", "derive", "Derivations",
           "CountedGate", "Comparison", "AnswerTable", "compare_equal", "compare_member"]
