"""TRANSITIONAL: the per-mechanism sessions and components that the graph-native convergence will replace.

These are per-mechanism interfaces that predate the shared graph. Most keep private state beside the working graph
(span spans, spelling, exact-context counts, gates, quantity records, comparison tables). The slot memory is now
Entity nodes and slot edges in a working graph (the document's, inside a composed session), but ``SlotSession`` is
still a per-mechanism interface. They are kept,
unchanged and parity-tested, because the frozen candidates and their checkpoints (``ov-st-mix4em``, ``nr7-em``)
are built from them. **New experiments must not add private state alongside them**: new state goes on
``qlm.graph.Graph`` (typed nodes, exact attributes, edges, provenance), is addressed through the addressing
contract (``qlm.graph.Same``, ``Follow``, ...), and is transformed by ``qlm.capabilities``.

- slots: ``SlotTables``, ``SlotSession``; span copy: ``SpanCopySession``;
- the open vocabulary: ``SpellVocab``, ``SpellSession``, ``CharNgram``;
- the exact-context memory and mixtures: ``ExactMemory``, ``Gate``, ``mix_log_linear``, ``mix_linear``;
- the native composition: ``Composition``, ``ComposedSession``;
- quantities and derivations: ``QuantityLexicon``, ``QuantityState``, ``quantity_frame``, ``derive``,
  ``Derivations``, ``ValueReadSession``; the named read-policy registry ``register_read_policy`` /
  ``read_policies`` (derivation policies registered from Python);
- computation reads: ``CountedGate``, ``Comparison``, ``AnswerTable``, ``compare_equal``, ``compare_member``.

**Deprecated** (14 Dec 2026; using one warns, see ``DEPRECATED``): ``derive``, ``Derivations``, ``ValueReadSession``
(the Python-only derivation routes) and ``SpanCopySession``.
"""
import warnings as _warnings

from . import _engine
from ._engine import (AnswerTable, CharNgram, Comparison, ComposedSession, Composition, CountedGate,  # noqa: F401
                      ExactMemory, Gate, QuantityLexicon, QuantityState, SlotSession, SlotTables,
                      SpellSession, SpellVocab, compare_equal, compare_member,
                      mix_linear, mix_log_linear, quantity_frame)
from .session import read_policies, register_read_policy  # noqa: F401

# Deprecated (owner, 14 Dec 2026): the Python-only derivation routes and the standalone span copy. Each still works
# unchanged; using it warns. They are retired once their consumers are audited. What replaces each:
DEPRECATED = {
    "derive": "a checkpoint's numeric read in a composed session (qlm.load(...).session()), which derives natively",
    "Derivations": "the Result nodes a composed session's numeric read writes on the document graph",
    "ValueReadSession": "a composed session's numeric read (qlm.load(...).session())",
    "SpanCopySession": "the copy read, a distribution step of a composed session (qlm_block::copy_read)",
}


def __getattr__(name):
    if name in DEPRECATED:
        _warnings.warn(f"qlm.transitional.{name} is deprecated and will be retired: use {DEPRECATED[name]}",
                       DeprecationWarning, stacklevel=2)
        return getattr(_engine, name)
    raise AttributeError(f"module 'qlm.transitional' has no attribute '{name}'")

__all__ = ["SlotTables", "SlotSession", "SpanCopySession",
           "SpellVocab", "SpellSession", "CharNgram",
           "ExactMemory", "Gate", "mix_log_linear", "mix_linear",
           "Composition", "ComposedSession",
           "QuantityLexicon", "QuantityState", "quantity_frame", "derive", "Derivations", "ValueReadSession",
           "register_read_policy", "read_policies",
           "CountedGate", "Comparison", "AnswerTable", "compare_equal", "compare_member"]
