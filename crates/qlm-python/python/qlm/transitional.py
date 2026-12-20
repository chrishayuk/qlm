"""TRANSITIONAL: the per-mechanism sessions and components that the graph-native convergence will replace.

These are per-mechanism interfaces that predate the shared graph. Most keep private state beside the working graph
(spelling, gates, quantity records, comparison tables). The slot memory is now
Entity nodes and slot edges in a working graph (the document's, inside a composed session), but ``SlotSession`` is
still a per-mechanism interface. They are kept,
unchanged and parity-tested, because the frozen candidates and their checkpoints (``ov-st-mix4em``, ``nr7-em``)
are built from them. **New experiments must not add private state alongside them**: new state goes on
``qlm.graph.Graph`` (typed nodes, exact attributes, edges, provenance), is addressed through the addressing
contract (``qlm.graph.Same``, ``Follow``, ...), and is transformed by ``qlm.capabilities``.

- slots: ``SlotTables``, ``SlotSession``;
- the open vocabulary: ``SpellVocab``, ``SpellSession``, ``CharNgram``;
- the exact-context memory's mixtures: ``Gate``, ``mix_log_linear``, ``mix_linear`` (the memory itself, ``ExactMemory``,
  is learning: ``qlm.learn.ExactMemory``, since 19 Dec 2026, when format 3 admitted it);
- the native composition: ``Composition``, ``ComposedSession``;
- quantities and derivations: ``QuantityLexicon``, ``quantity_frame``, ``derive``,
  ``Derivations``, ``ValueReadSession``; the named read-policy registry ``register_read_policy`` /
  ``read_policies`` (derivation policies registered from Python);
- computation reads: ``CountedGate``, ``Comparison``, ``AnswerTable``, ``compare_equal``, ``compare_member``.

**Deprecated** (14 Dec 2026; using one warns, see ``DEPRECATED``): ``derive``, ``Derivations``, ``ValueReadSession``
(the Python-only derivation routes).

**Test-only** (17 Dec 2026, see ``TEST_ONLY``): ``QuantityState``, a frame's quantity state built from its tokens
outside any session. Only two research-parity harnesses use it (python/tests/test_compute.py, test_graph_state.py);
python/tests/test_transitional_quarantine.py fails if anything else does. Removal condition: T2 (the scorer's
Document facts come from the graph); the harnesses then move to a composed session's read trace.

**Retired** (see ``RETIRED``): ``SpanCopySession`` (14 Dec 2026), the standalone span copy, which no checkpoint or
experiment used; the copy read of a composed session replaces it. ``CountedGate.open`` (17 Dec 2026, S2.2): the gate's
open test is decided once, by the numeric read's configuration through the selection contract.
"""
import warnings as _warnings

from . import _engine
from ._engine import (AnswerTable, CharNgram, Comparison, ComposedSession, Composition, CountedGate,  # noqa: F401
                      Gate, QuantityLexicon, SlotSession, SlotTables,
                      SpellSession, SpellVocab, compare_equal, compare_member,
                      mix_linear, mix_log_linear, quantity_frame)
from .session import read_policies, register_read_policy  # noqa: F401

# Deprecated (owner, 14 Dec 2026): the Python-only derivation routes. Each still works unchanged; using it warns.
# They are retired once their consumers are audited. What replaces each:
DEPRECATED = {
    "derive": "a checkpoint's numeric read in a composed session (qlm.load(...).session()), which derives natively",
    "Derivations": "the Result nodes a composed session's numeric read writes on the document graph",
    "ValueReadSession": "a composed session's numeric read (qlm.load(...).session())",
}

# Test-only (T1.2c-b, 17 Dec 2026): kept for the two research-parity harnesses named above, nothing else.
TEST_ONLY = {
    "QuantityState": "removed at T2, when the scorer's Document facts come from the graph; the harnesses then read a "
                     "composed session's read trace (\"derivations\": true)",
}

# Retired: gone from the engine. Naming one says what replaced it and where the last engine that has it is tagged.
RETIRED = {
    "SpanCopySession": "14 Dec 2026; use the copy read, a distribution step of a composed session "
                       "(qlm_block::copy_read); the last engine with it is the tag archive/span-copy-2026-12-14",
    # a method, listed so the removal is recorded where the module's retirements are
    "CountedGate.open": "17 Dec 2026 (S2.2); the gate's open test is decided once, by the numeric read's "
                        "configuration through the selection contract (qlm_block::cycle::selection); a CountedGate "
                        "keeps its counts; the last engine with it is the tag archive/counted-gate-open-2026-12-17",
}


def __getattr__(name):
    if name in DEPRECATED:
        _warnings.warn(f"qlm.transitional.{name} is deprecated and will be retired: use {DEPRECATED[name]}",
                       DeprecationWarning, stacklevel=2)
        return getattr(_engine, name)
    if name in TEST_ONLY:
        return getattr(_engine, name)
    if name in RETIRED:
        raise AttributeError(f"qlm.transitional.{name} was retired on {RETIRED[name]}")
    raise AttributeError(f"module 'qlm.transitional' has no attribute '{name}'")

__all__ = ["SlotTables", "SlotSession",
           "SpellVocab", "SpellSession", "CharNgram",
           "Gate", "mix_log_linear", "mix_linear",
           "Composition", "ComposedSession",
           "QuantityLexicon", "quantity_frame", "derive", "Derivations", "ValueReadSession",
           "register_read_policy", "read_policies",
           "CountedGate", "Comparison", "AnswerTable", "compare_equal", "compare_member"]
