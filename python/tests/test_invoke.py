"""The capability cycle from Python (qlm.capabilities): address scores -> filter -> bind -> execute -> write a
Result node; a later step consumes the written result; writes disabled; refusals. Self-contained: the frozen
MID-CURRICULUM-001 library is a repository fixture."""
import json
import os

import pytest

from qlm import capabilities as C
from qlm import graph as G

FIX = os.path.join(os.path.dirname(__file__), "../../crates/qlm-synth/tests/fixtures/curriculum001-library.json")
NAMES = ["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]
BOUNDS = dict(top_caps=3, max_operands=8, max_bindings=64, result_bits=4096, work_bits=8192)


@pytest.fixture(scope="module")
def caps():
    lib = json.load(open(FIX))["capabilities"]
    return [C.Invocable(json.dumps(lib[n]["operation"]), name=n, domain="non_negative_integers",
                        work=1 << 16, store_bits=1 << 16) for n in NAMES]


def problem(values):
    g = G.Graph.typed(max_nodes=256, max_edges=256)
    for v in values:
        n = g.add_node("quantity", mode="observed", op="record")
        g.set_attr(n, "value", v)
    return g, g.add_node("goal", mode="observed", op="question")


def keys():
    k = C.CountedKeys(3, 0.5)
    for c, texts in enumerate([["sum of", "add together"], ["twice", "double it"], ["minus", "take away"]]):
        for t in texts:
            k.count(c, ["w:" + w for w in t.split()])
    return k


def binds():
    b = C.BindTable(0.5)
    for _ in range(5):
        b.count(2, 2, 0, ["rank:0"]); b.count(2, 2, 1, ["rank:1"])
    return b


def test_address_bind_execute_write(caps):
    g, goal = problem([9, 4])
    out = C.invoke_step(g, goal, caps, keys().log_posterior(["w:minus"]), binds(), C.operands(g), **BOUNDS)
    best = out[0]
    assert NAMES[best["cap"]] == "arithmetic.subtract" and best["value"] == 5
    assert g.kind(best["node"]) == "result"
    p = g.provenance(best["node"])
    assert p["mode"] == "acquired" and p["op"] == "arithmetic.subtract"
    assert p["by"] == caps[2].id
    assert abs(sum(c["prob"] for c in out) - 1) < 1e-12


def test_a_later_step_consumes_the_result(caps):
    g, goal = problem([3, 4])
    s1 = C.invoke_step(g, goal, caps, keys().log_posterior(["w:sum", "w:of"]), binds(), C.operands(g), **BOUNDS)
    r = s1[0]["node"]
    assert s1[0]["value"] == 7
    ops = [(n, f) for n, f in C.operands(g) if "kind:quantity" in f or n == r]
    s2 = C.invoke_step(g, goal, caps, keys().log_posterior(["w:twice"]), binds(), ops, require=r, **BOUNDS)
    assert NAMES[s2[0]["cap"]] == "arithmetic.double" and s2[0]["value"] == 14
    assert r in s2[0]["operands"]


def test_writes_disabled_and_refusals(caps):
    g, goal = problem([3, 4])
    out = C.invoke_step(g, goal, caps, keys().log_posterior([]), binds(), C.operands(g), write=False, **BOUNDS)
    assert all(c["node"] is None for c in out)
    assert g.nodes_of("result") == []
    g2, goal2 = problem([-3])
    assert C.invoke_step(g2, goal2, caps, keys().log_posterior(["w:twice"]), binds(), C.operands(g2), **BOUNDS) == []
    with pytest.raises(ValueError, match="address scores"):
        C.invoke_step(g, goal, caps, [0.0], binds(), C.operands(g), **BOUNDS)
    with pytest.raises(ValueError):
        C.CountedKeys(0, 1.0)
    with pytest.raises(ValueError):
        C.Invocable("{}", name="x", domain="weird", work=1, store_bits=1)


def test_state_features(caps):
    g, _ = problem([1, 2])
    f = C.state_features(g)
    assert "state:quantities=2" in f and "state:results=0" in f


# R11a (operand reuse) and R11b (caller-declared constants).

def cap(name):
    lib = json.load(open(FIX))["capabilities"]
    return C.Invocable(json.dumps(lib[name]["operation"]), name=name, domain="non_negative_integers",
                       work=1 << 16, store_bits=1 << 16)


@pytest.mark.parametrize("name,x,want", [("arithmetic.multiply", 7, 49), ("arithmetic.add", 6, 12)])
def test_reuse_expresses_square_and_double(name, x, want):
    g, goal = problem([x])
    ops = C.operands(g)
    c = [cap(name)]
    assert C.invoke_step(g, goal, c, [0.0], C.BindTable(0.5), ops, **BOUNDS) == []
    out = C.invoke_step(g, goal, c, [0.0], C.BindTable(0.5), ops, bindings="with_repetition", **BOUNDS)
    q = ops[0][0]
    assert len(out) == 1 and out[0]["value"] == want and out[0]["operands"] == [q, q]
    assert [d for d, _ in g.edges(out[0]["node"], "derived_from")] == [q, q]


def test_a_declared_constant_expresses_successor():
    g, goal = problem([9])
    one = C.write_constant(g, 1)
    assert C.is_constant(g, one) and g.provenance(one)["mode"] == "supplied"
    assert C.state_features(g) == ["state:quantities=1", "state:results=0"]
    ops = C.operands(g)
    assert ops[1] == (one, ["kind:constant", "constant:1"])
    b = C.BindTable(0.5)
    for _ in range(5):
        b.count(0, 2, 0, ["kind:quantity"]); b.count(0, 2, 1, ["kind:constant", "constant:1"])
    out = C.invoke_step(g, goal, [cap("arithmetic.add")], [0.0], b, ops, **BOUNDS)
    assert out[0]["value"] == 10 and out[0]["operands"] == [ops[0][0], one]
    assert [d for d, _ in g.edges(out[0]["node"], "derived_from")] == [ops[0][0], one]


def test_binding_order_bound_and_switch():
    g, goal = problem([1, 10, 100])
    ops = C.operands(g)
    x = [n for n, _ in ops]
    c = [cap("arithmetic.add")]
    run = lambda **kw: C.invoke_step(g, goal, c, [0.0], C.BindTable(0.5), ops, write=False,
                                     **{**BOUNDS, **kw})
    rep = [o["operands"] for o in run(bindings="with_repetition")]
    assert rep == [[x[i], x[j]] for i in range(3) for j in range(3)]
    assert [o["operands"] for o in run()] == [p for p in rep if p[0] != p[1]]
    assert len(run(bindings="with_repetition", max_bindings=9)) == 9
    with pytest.raises(ValueError, match="more than 8 bindings"):
        run(bindings="with_repetition", max_bindings=8)
    with pytest.raises(ValueError, match="unknown bindings"):
        run(bindings="reuse")


def test_add_constant_is_a_deprecated_alias_of_write_constant():
    g, _ = problem([9])
    with pytest.warns(DeprecationWarning):
        n = C.add_constant(g, 3)
    assert C.is_constant(g, n)
