"""The package's layout (no research data needed): every engine name is exposed in exactly one module of the
architecture, ``qlm.__all__`` is exactly the stable set, and a moved name is still reachable at the top level for
one release, with a DeprecationWarning naming its new home.

    python -m pytest python/tests/test_package_layout.py
"""
import importlib
import warnings

import pytest

import qlm
from qlm import _engine

STABLE = {"load", "pull", "Model", "Attention", "Context", "Ranked", "Row", "tokenize", "softmax",
          "__version__", "ENGINE_REVISION", "ENGINE_BINARY"}
MODULES = ["qlm"] + [f"qlm.{m}" for m in qlm.SUBMODULES]
# engine functions the package wraps rather than re-exports (engine name -> the module whose wrapper it is)
WRAPPED = {"pull": "qlm"}


def engine_names():
    return sorted(n for n in dir(_engine) if not n.startswith("__") or n == "__version__")


def exposing(name):
    """The modules that expose an engine name: in their __all__, or served test-only through their TEST_ONLY registry
    (qlm.transitional's: kept for named harnesses, with a removal condition, and deliberately not in __all__)."""
    out = []
    for m in MODULES:
        mod = importlib.import_module(m)
        if name in getattr(mod, "__all__", ()) or name in getattr(mod, "TEST_ONLY", {}):
            obj = getattr(mod, name)
            if obj is getattr(_engine, name) or WRAPPED.get(name) == m:
                out.append(m)
    return out


def test_stable_all_is_exactly_the_stable_set():
    assert set(qlm.__all__) == STABLE
    assert len(qlm.__all__) == len(STABLE)


@pytest.mark.parametrize("name", engine_names())
def test_every_engine_name_is_in_exactly_one_module(name):
    assert len(exposing(name)) == 1, f"{name}: exposed in {exposing(name)}"


def test_submodules_export_only_what_they_define():
    for m in MODULES[1:]:
        mod = importlib.import_module(m)
        assert mod.__doc__, f"{m} has no docstring"
        for n in mod.__all__:
            assert hasattr(mod, n), f"{m}.{n} in __all__ but missing"


def test_a_test_only_name_is_not_also_exported():
    for m in MODULES:
        mod = importlib.import_module(m)
        assert not set(getattr(mod, "TEST_ONLY", {})) & set(mod.__all__), f"{m}: a TEST_ONLY name is in __all__"


def test_no_name_in_two_submodules():
    seen = {}
    for m in MODULES:
        for n in importlib.import_module(m).__all__:
            assert n not in seen, f"{n} in {seen.get(n)} and {m}"
            seen[n] = m


def test_moved_names_warn_and_resolve():
    for name, new in [("BlockModel", "block"), ("Hmm", "learn"), ("Graph", "graph"),
                      ("SlotData", "block"), ("call_operation", "capabilities"), ("Metrics", "observe"),
                      ("Session", "block")]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            obj = getattr(qlm, name)
        assert obj is getattr(importlib.import_module(f"qlm.{new}"), name)
        assert len(w) == 1 and issubclass(w[0].category, DeprecationWarning)
        assert f"qlm.{new}.{name}" in str(w[0].message)


def test_stable_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n in STABLE:
            getattr(qlm, n)
        for m in qlm.SUBMODULES:
            getattr(qlm, m)


def test_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError):
        qlm.no_such_name  # noqa: B018
    assert not hasattr(qlm, "no_such_name")


def test_retired_names_say_what_replaced_them():
    import qlm.transitional as t
    for name, why in t.RETIRED.items():
        with pytest.raises(AttributeError, match="retired") as e:
            getattr(t, name)
        assert why in str(e.value)
        last = {"SlotSession": "345a495e", "ValueReadSession": "345a495e", "SpellSession": "345a495e"}
        assert last.get(name, "archive/") in why
        assert name not in t.__all__ and not hasattr(qlm._engine, name)


def test_transitional_says_so():
    import qlm.transitional as t
    assert t.__doc__.startswith("TRANSITIONAL")
    assert "must not add private state" in t.__doc__


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_engine_binary_is_the_loaded_extension():
    import os
    assert os.path.isabs(qlm.ENGINE_BINARY) and qlm.ENGINE_BINARY == os.path.abspath(_engine.__file__)
    assert len(qlm.observe.file_sha256(qlm.ENGINE_BINARY)) == 64


GRAPH_READS = {"attr", "current", "dense", "edges", "incoming", "kind", "model_ref", "node_ref", "nodes_of", "provenance",
               "resolve", "surface", "token", "with_attr"}


def test_a_graph_can_only_be_read():
    """Rust alone writes the model's state: a session's copy has no writer, and Python cannot make a graph."""
    graph = qlm.graph.Graph
    assert {n for n in vars(graph) if not n.startswith("_")} == GRAPH_READS
    with pytest.raises(TypeError):
        graph()


def test_composed_sessions_reject_external_scorers_before_opening_a_document():
    from qlm import transitional
    from qlm.session import Session

    for namespace in (qlm, transitional, importlib.import_module("qlm.session")):
        for name in ("register_read_policy", "read_policies", "policy_for"):
            assert not hasattr(namespace, name)

    def forbidden(*args):
        pytest.fail("a caller supplied score was requested")

    # A callback must fail during argument binding, before accessing any model.
    with pytest.raises(TypeError):
        qlm.Model.session(None, read_policy=forbidden)
    with pytest.raises(TypeError):
        qlm.Model.session(None, 16, forbidden)
    with pytest.raises(TypeError):
        Session(None, None, 16, forbidden)


def test_slot_writer_data_cannot_run_a_document():
    import numpy as np
    from qlm.block import CheckpointSections, SlotData
    classes = np.array([0, 1], dtype=np.int64)
    mask = np.array([False, True])
    args = dict(recency=0.5, rho=0.25, carry=True, consume=False)
    data = SlotData(classes, mask, mask, 1, **args)
    for name in ("push", "commit", "next_log_probs", "boost", "state"):
        assert not hasattr(data, name)
    for name in ("slot_session", "spell_session"):
        assert not hasattr(CheckpointSections, name)
    with pytest.raises(ValueError, match="end token"):
        SlotData(classes, mask, mask, 2, **args)
    with pytest.raises(ValueError, match="cover"):
        SlotData(classes, mask[:1], mask, 1, **args)
