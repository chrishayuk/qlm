"""Dense node features through the bindings (no research data needed): what is stored is read back, and what is refused.

    python -m pytest python/tests/test_dense.py
"""
import numpy as np
import pytest

from qlm.graph import Graph, StateError


def test_errors():
    g = Graph.typed(max_nodes=4, max_edges=1, max_dense_values=8)
    g.declare_dense("key", 4)
    n = g.add_node("entity", mode="supplied", op="key")
    g.set_dense(n, "key", np.array([1.0, 2.0, 3.0, 4.0]))  # a 1-D array, or a list
    with pytest.raises(StateError, match="width"):
        g.declare_dense("key", 5)
    with pytest.raises(StateError, match="length"):
        g.set_dense(n, "key", [1.0, 2.0])
    with pytest.raises(StateError, match="finite"):
        g.set_dense(n, "key", [1.0, float("nan"), 0.0, 0.0])
    with pytest.raises(StateError, match="undeclared"):
        g.set_dense(n, "nothing", [1.0])
    with pytest.raises(StateError, match="budget"):
        z = Graph.typed(max_nodes=2, max_edges=1)  # max_dense_values defaults to 0: dense writes are refused
        z.declare_dense("h", 1)
        z.set_dense(z.add_node("entity", mode="supplied", op="x"), "h", [1.0])
    assert g.dense(n, "key") == [1.0, 2.0, 3.0, 4.0]


def test_token_nodes_carry_dense_features_by_their_returned_ids():
    g = Graph.typed(max_nodes=8, max_edges=2, max_dense_values=100)
    assert g.current() is None
    g.declare_dense("ctx", 2)
    t0 = g.add(3)
    e = g.add_node("entity", mode="observed", op="fixture")  # a typed node between tokens: the id space is shared
    t1 = g.add(4)
    assert g.current() == t1 and t0 != t1 and e not in (t0, t1)
    g.set_dense(t0, "ctx", [1.0, 0.0])
    g.set_dense(t1, "ctx", [0.0, 2.0])
    assert g.dense(t1, "ctx") == [0.0, 2.0]
    assert g.dense(t0, "ctx") == [1.0, 0.0]
