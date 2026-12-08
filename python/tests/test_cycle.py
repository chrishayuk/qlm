"""The bounded cycle from Python (qlm.capabilities.run_cycle): the triangular composition from multiply, add and
quotient with constants 1 and 2; an effect then a query; a dense map; per-kind budgets; errors. Self-contained: the
frozen MID-CURRICULUM-001 library is a repository fixture. Value-comparing goal tests here are ORACLES (evaluation
controls of the tests), never inference."""
import json
import math
import os

import pytest

from qlm import capabilities as C
from qlm import graph as G

FIX = os.path.join(os.path.dirname(__file__), "../../crates/qlm-synth/tests/fixtures/curriculum001-library.json")
NEG = float("-inf")
REGION = dict(max_nodes=16, max_edges=16, max_dense_values=64)
STEPS = {"base": 16, "per_unit": 0, "max": 16}


def cap(name):
    lib = json.load(open(FIX))["capabilities"]
    return C.Invocable(json.dumps(lib[name]["operation"]), name=name, domain="non_negative_integers",
                       work=1 << 16, store_bits=1 << 16)


def bounds(**kw):
    b = dict(max_steps=3, beam=4, max_branches=1, max_rejected_nodes=100, max_expansions=[1000] * 3,
             max_work=[1 << 40] * 3, kind_log_prior=[0.0] * 3, region=REGION)
    b.update(kw)
    return b


def invoke(caps, address, bind, **kw):
    d = dict(caps=caps, address=address, bind=bind, top_caps=8, max_operands=16, max_bindings=256,
             bindings="distinct", result_bits=4096, work_bits=8192)
    d.update(kw)
    return d


def oracle(want):
    return lambda info: "accept" if info["step_values"][0] == want else "continue"


def triangular_tables():
    caps = [cap("arithmetic.multiply"), cap("arithmetic.add"), cap("arithmetic.quotient")]
    b = C.BindTable(0.5)
    for _ in range(5):
        b.count(1, 2, 0, ["kind:quantity"]); b.count(1, 2, 1, ["constant:1"])
        b.count(0, 2, 0, ["kind:quantity"]); b.count(0, 2, 1, ["kind:result"])
        b.count(2, 2, 0, ["kind:result"]); b.count(2, 2, 1, ["constant:2"])
    return caps, b


def test_the_triangular_composition():
    caps, b = triangular_tables()
    g = G.Graph.typed(max_nodes=10_000, max_edges=64)
    n = g.add_node("quantity", mode="observed", op="record")
    g.set_attr(n, "value", 9)
    one, two = C.write_constant(g, 1), C.write_constant(g, 2)
    # a research scorer: per-depth address scores (multiply, add, quotient), here a callable
    table = [[-3.0, 0.0, -3.0], [0.0, -3.0, -3.0], [-3.0, -3.0, 0.0]]
    address = lambda p: table[p["depth"]]
    out = C.run_cycle(g, [n], [one, two], goal_test=oracle(45), invoke=invoke(caps, address, b), **bounds())
    assert out["status"] == "reached"
    best = out["chains"][0]
    assert best["verdict"] == "accept"
    ids = [c.id for c in caps]
    assert best["template"] == [
        {"kind": "invoke", "op": ids[1], "operands": [{"input": 0}, {"constant": 0}]},
        {"kind": "invoke", "op": ids[0], "operands": [{"input": 0}, {"step": 0, "output": 0}]},
        {"kind": "invoke", "op": ids[2], "operands": [{"step": 1, "output": 0}, {"constant": 1}]},
    ]
    r = [s[0] for s in best["results"]]
    assert [g.attr(x, "value") for x in r] == [10, 90, 45]
    assert [d for d, _ in g.edges(r[2], "derived_from")] == [r[1], two]
    assert [d for d, _ in g.edges(r[1], "derived_from")] == [n, r[0]]
    assert len(best["template_id"]) == 64
    assert abs(sum(c for _, c in best["step_log_scores"]) - best["log_score"]) < 1e-12
    assert out["expansions_by_kind"]["invoke"] > 0 and out["expansions_by_kind"]["effect"] == 0
    # the same composition from per-depth score lists, deterministically
    g2 = G.Graph.typed(max_nodes=10_000, max_edges=64)
    n2 = g2.add_node("quantity", mode="observed", op="record")
    g2.set_attr(n2, "value", 9)
    c2 = [C.write_constant(g2, 1), C.write_constant(g2, 2)]
    out2 = C.run_cycle(g2, [n2], c2, goal_test=oracle(45), invoke=invoke(caps, table, b), **bounds())
    assert [c["template_id"] for c in out2["chains"]] == [c["template_id"] for c in out["chains"]]


def test_an_effect_then_a_query_and_the_type_goal():
    g = G.Graph.typed(max_nodes=1000, max_edges=16)
    a, b = (g.add_node("entity", mode="observed", op="name") for _ in range(2))
    C.observe(g, a, 10, mode="observed", op="stated", max_versions=16)
    C.observe(g, b, 2, mode="observed", op="stated", max_versions=16)
    n = g.add_node("quantity", mode="observed", op="record")
    g.set_attr(n, "value", 3)
    give = C.Effect.from_terms(2, [["SUB", "r0", "n"], ["ADD", "r1", "n"]], steps=STEPS)
    have = C.Effect.from_terms(1, None, "r0", steps=STEPS)
    effect = dict(effects=[give, have], score=[[0.0, NEG], [NEG, 0.0]], top_effects=4, max_bindings=16,
                  max_versions=16, store_bits=1 << 16, work=64, region=REGION, result_bits=256, work_bits=512)
    out = C.run_cycle(g, [a, b, n], [], goal_test={"kind": "result", "carries": "value"}, effect=effect,
                      **bounds(max_steps=2, beam=8))
    assert out["status"] == "reached"
    got = sorted((c["template"][1]["operands"][0]["version"]["output"], g.attr(c["results"][1][0], "value"))
                 for c in out["chains"] if c["verdict"] == "accept")
    assert got == [(0, 7), (1, 5)]
    assert out["chains"][0]["template"][0]["operands"][2] == {"input": 2}


def test_a_dense_map():
    g = G.Graph.typed(max_nodes=100, max_edges=8, max_dense_values=64)
    g.declare_dense("emb", 2)
    g.declare_dense("role", 3)
    x = g.add_node("entity", mode="observed", op="name")
    g.set_dense(x, "emb", [1.0, 2.0])
    up = C.DenseMap("up", "emb", "role", [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]])
    assert up.id == C.DenseMap("renamed", "emb", "role", [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]]).id
    out = C.run_cycle(g, [x], [], goal_test={"kind": "result", "carries": "role"},
                      dense=dict(maps=[up], score=[[0.0]], top_maps=2, max_operands=4), **bounds(max_steps=1))
    assert out["status"] == "reached"
    r = out["chains"][0]["results"][0][0]
    assert g.dense(r, "role") == [1.0, 2.0, 0.0] and g.dense(x, "role") is None
    assert out["work_by_kind"]["dense"] == 6


def test_stopping_rejection_and_errors():
    caps = [cap("arithmetic.multiply"), cap("arithmetic.add")]
    g = G.Graph.typed(max_nodes=1000, max_edges=16)
    x = g.add_node("quantity", mode="observed", op="record")
    g.set_attr(x, "value", 3)
    inv = invoke(caps, [[0.0, 0.0]], C.BindTable(0.5), bindings="with_repetition")
    # a stopping log-probability enters the score (a Continue at the last depth is a rejection record, verdict
    # "continue": it can never be extended)
    out = C.run_cycle(g, [x], [], goal_test=lambda i: ("continue", math.log(0.25)), invoke=inv,
                      **bounds(max_steps=1))
    assert out["chains"] == []
    c = out["rejected"][0]
    assert c["verdict"] == "continue"
    assert abs(c["log_score"] - (c["step_log_score"][1] + math.log(0.75))) < 1e-12
    # rejections are recorded; storage bounded
    out = C.run_cycle(g, [x], [], goal_test=lambda i: "reject", invoke=inv,
                      **bounds(max_steps=1, max_rejected_nodes=1))
    assert [r["results"] is None for r in out["rejected"]] == [False, True]
    # every bound is required; a bad verdict or scorer raises
    with pytest.raises(TypeError):
        C.run_cycle(g, [x], [], goal_test=lambda i: "accept", invoke=inv)
    with pytest.raises(ValueError, match="verdict"):
        C.run_cycle(g, [x], [], goal_test=lambda i: "maybe", invoke=inv, **bounds())
    with pytest.raises(ValueError, match="scores"):
        C.run_cycle(g, [x], [], goal_test=lambda i: "accept", invoke=dict(inv, address=[[0.0]]), **bounds())
    with pytest.raises(ValueError, match="top_caps"):
        bad = dict(inv)
        del bad["top_caps"]
        C.run_cycle(g, [x], [], goal_test=lambda i: "accept", invoke=bad, **bounds())
    out = C.run_cycle(g, [x], [], goal_test=lambda i: "continue", invoke=inv,
                      **bounds(max_expansions=[1, 0, 0]))
    assert out["status"] == "spent" and out["expansions_by_kind"] == {"invoke": 1, "effect": 0, "dense": 0}


def test_a_raising_goal_test_stops_the_cycle_and_re_raises():
    caps = [cap("arithmetic.multiply"), cap("arithmetic.add")]
    g = G.Graph.typed(max_nodes=1000, max_edges=16)
    x = g.add_node("quantity", mode="observed", op="record")
    g.set_attr(x, "value", 3)
    inv = invoke(caps, [[0.0, 0.0]], C.BindTable(0.5), bindings="with_repetition")
    calls = []

    class Boom(Exception):
        pass

    def test(info):
        calls.append(info["depth"])
        raise Boom("goal test failed")

    with pytest.raises(Boom, match="goal test failed"):
        C.run_cycle(g, [x], [], goal_test=test, invoke=inv, **bounds(max_steps=3))
    assert calls == [1]  # before: every later step was tested (and rejected) after the first exception


def test_the_scoped_route_keeps_one_derivation():
    g = G.Graph.typed(max_nodes=1000, max_edges=16)
    a, b = (g.add_node("entity", mode="observed", op="name") for _ in range(2))
    C.observe(g, a, 10, mode="observed", op="stated", max_versions=16)
    C.observe(g, b, 20, mode="observed", op="stated", max_versions=16)
    n1, n2 = (g.add_node("quantity", mode="observed", op="record") for _ in range(2))
    g.set_attr(n1, "value", 3)
    g.set_attr(n2, "value", 4)
    give = C.Effect.from_terms(2, [["SUB", "r0", "n"], ["ADD", "r1", "n"]], steps=STEPS)
    effect = dict(effects=[give], score=[[0.0]], top_effects=4, max_bindings=16, max_versions=16,
                  store_bits=1 << 16, work=64, region=REGION, result_bits=256, work_bits=512)
    scope = {"keep": 1, "region": dict(max_nodes=1000, max_edges=64, max_dense_values=0)}
    out = C.run_cycle(g, [a, b, n1, n2], [], goal_test=lambda i: "accept", effect=effect, scope=scope,
                      **bounds(max_steps=1, beam=2))
    assert out["status"] == "reached" and len(out["chains"]) == 1
    ch = out["chains"][0]
    assert ch["events"][0] is not None and ch["events"][0] in g.nodes_of("event")
    # one current state per entity: the kept derivation's
    assert C.current_state(g, a).kind == "value"
    assert C.versions(g, a)[-1] in ch["results"][0]
