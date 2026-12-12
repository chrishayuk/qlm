"""Dense node features through the bindings (no research data needed): parity with the synthetic reference
(address, softmax, read, transform) and the errors of each step.

    python -m pytest python/tests/test_dense.py
"""
import json
from pathlib import Path

import numpy as np
import pytest

from qlm.graph import Combination, Graph, StateError, apply_matrix, normalise

FIXTURE = Path(__file__).resolve().parents[2] / "crates/qlm-wgraph/tests/fixtures/dense_read_synth.json"
TOL = 1e-12


def synth():
    fx = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in json.loads(FIXTURE.read_text()).items()}
    g = Graph.typed(max_nodes=32, max_edges=4, max_dense_values=1000)
    g.declare_dense("query", 5)
    g.declare_dense("key", 4)
    g.declare_dense("value", 6)
    keys = []
    for i in range(11):
        n = g.add_node("entity", mode="supplied", op="key")
        g.set_dense(n, "key", fx["keys"][i])  # a 1-D array
        g.set_dense(n, "value", fx["node_vectors"][i].tolist())  # a list
        g.set_attr(n, "dist", int(fx["node_distance"][i]))
        keys.append(n)
    queries = []
    for q in fx["query"]:
        n = g.add_node("goal", mode="supplied", op="query")
        g.set_dense(n, "query", q)
        queries.append(n)
    return g, keys, queries, fx


def test_parity_with_the_synthetic_reference():
    g, keys, queries, fx = synth()
    diffs = {"scores": 0.0, "weights": 0.0, "read": 0.0, "output": 0.0}
    for i, qn in enumerate(queries):
        scored = g.address_dense(qn, "query", "key", fx["Q"], fx["K"], bias_attr="dist", beta=fx["beta"])
        assert sorted(n for n, _ in scored) == keys
        assert [s for _, s in scored] == sorted((s for _, s in scored), reverse=True)
        weights = normalise(scored, "softmax", temperature=1.0)
        by_key = lambda xs: np.array([dict(xs)[k] for k in keys])  # noqa: E731
        read = np.array(g.read_dense(weights, "value"))
        out = np.array(apply_matrix(fx["V"], read))
        for name, got in (("scores", by_key(scored)), ("weights", by_key(weights)), ("read", read), ("output", out)):
            diffs[name] = max(diffs[name], float(np.max(np.abs(got - fx[name][i]))))
        # The write-back stores exactly what the transform returned.
        g.declare_dense("out", 3)
        g.set_dense_transformed(qn, "out", fx["V"], read)
        assert g.dense(qn, "out") == list(out)
    print("dense parity max abs diff:", diffs)
    assert all(d <= TOL for d in diffs.values()), diffs


def test_errors():
    g, keys, queries, fx = synth()
    with pytest.raises(StateError, match="width"):
        g.declare_dense("key", 5)
    with pytest.raises(StateError, match="length"):
        g.set_dense(keys[0], "key", [1.0, 2.0])
    with pytest.raises(StateError, match="finite"):
        g.set_dense(keys[0], "key", [1.0, float("nan"), 0.0, 0.0])
    with pytest.raises(StateError, match="undeclared"):
        g.set_dense(keys[0], "nothing", [1.0])
    with pytest.raises(StateError, match="without the dense type"):
        g.read_dense([(queries[0], 1.0)], "value")
    with pytest.raises(StateError, match="rows"):
        g.address_dense(queries[0], "query", "key", fx["K"], fx["K"])
    with pytest.raises(ValueError, match="together"):
        g.address_dense(queries[0], "query", "key", fx["Q"], fx["K"], bias_attr="dist")
    with pytest.raises(StateError, match="budget"):
        z = Graph.typed(max_nodes=2, max_edges=1)  # max_dense_values defaults to 0: dense writes are refused
        z.declare_dense("h", 1)
        z.set_dense(z.add_node("entity", mode="supplied", op="x"), "h", [1.0])
    assert g.dense(keys[0], "key") == list(fx["keys"][0])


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
    assert np.allclose(g.read_dense([(t0, 0.5), (t1, 0.5)], "ctx"), [0.5, 1.0])


def test_a_score_that_overflows_is_refused():
    g = Graph.typed(max_nodes=8, max_edges=4, max_dense_values=8)
    g.declare_dense("d", 1)
    q, a, b = (g.add_node("result", mode="supplied", op="x") for _ in range(3))
    g.set_dense(q, "d", [1e300])
    g.set_dense(a, "d", [1.0])
    g.set_dense(b, "d", [0.0])  # (1e300 * 1e10) * (0 * 1e10) is NaN
    with pytest.raises(StateError):
        g.address_dense(q, "d", "d", [[1e10]], [[1e10]])


def test_a_combination_is_its_definition_and_is_written_with_its_sources():
    r = np.random.default_rng(0)
    A, B, C, L = r.normal(size=(4, 3)), r.normal(size=(5, 3)), r.normal(size=(3, 4)), r.normal(size=(6, 4))
    c = Combination([4, 5, 6], 4, linear=[(0, None), (2, L)], products=[((0, A), (1, B), C)], constant=[1.0] * 4)
    s, x = r.normal(size=4), r.normal(size=5)
    want = 1 + s + L[2] + ((s @ A) * (x @ B)) @ C
    assert np.allclose(c.apply([s, x, {2: 1.0}]), want, atol=1e-13)
    with pytest.raises(StateError):
        c.apply([s, x, {6: 1.0}])
    with pytest.raises(StateError):
        Combination([4, 5], 4, linear=[(0, None)])  # an input nothing reads
    g = Graph.typed(max_nodes=8, max_edges=4, max_dense_values=32)
    for name, w in (("state", 4), ("read", 5), ("token", 6)):
        g.declare_dense(name, w)
    nodes = []
    for name, v in (("state", s), ("read", x), ("token", np.eye(6)[2])):
        nodes.append(g.add_node("result", mode="supplied", op="fixture"))
        g.set_dense(nodes[-1], name, v)
    n = g.write_combined("result", c, list(zip(nodes, ("state", "read", "token"))), "state", mode="statistical", op="step")
    assert np.allclose(g.dense(n, "state"), want, atol=1e-13)
    assert [e[0] for e in g.edges(n, "derived_from")] == nodes and g.provenance(n)["op"] == "step"
