"""Promotion from Python (qlm.capabilities.promote_template, R12): acquire -> compose -> verify (functional) ->
promote -> reuse. The cycle composes triangular from multiply, add and quotient in three steps; the chain's template
is promoted as it is returned; a later cycle with the extended library reaches triangular in one step. Verification
cases come from the test's own reference, n(n+1)/2, on inputs the cycle never saw. Value-comparing goal tests here are
ORACLES (evaluation controls), never inference."""
import json
import os

import pytest

from qlm import capabilities as C
from qlm import graph as G

FIX = os.path.join(os.path.dirname(__file__), "../../crates/qlm-synth/tests/fixtures/curriculum001-library.json")
REGION = dict(max_nodes=16, max_edges=16, max_dense_values=64)
BOUNDS = dict(work=1 << 16, store_bits=1 << 16, result_bits=4096, work_bits=8192, max_steps=1 << 30)
NAMES = ["arithmetic.multiply", "arithmetic.add", "arithmetic.quotient"]


def entries():
    lib = json.load(open(FIX))["capabilities"]
    return [json.dumps(lib[n]["operation"]) for n in NAMES]


def invocable(entry, name):
    return C.Invocable(entry, name=name, domain="non_negative_integers", work=1 << 16, store_bits=1 << 16)


def cases(ns):
    return [{"inputs": [n], "output": n * (n + 1) // 2} for n in ns]


def cycle(caps, address, bind, max_steps):
    g = G.Graph.typed(max_nodes=10_000, max_edges=64)
    n = g.add_node("quantity", mode="observed", op="record")
    g.set_attr(n, "value", 9)
    consts = [C.write_constant(g, 1), C.write_constant(g, 2)]
    inv = dict(caps=caps, address=address, bind=bind, top_caps=8, max_operands=16, max_bindings=256,
               bindings="distinct", result_bits=4096, work_bits=8192)
    return C.run_cycle(g, [n], consts, goal_test=lambda i: "accept" if i["step_values"][0] == 45 else "continue",
                       invoke=inv, max_steps=max_steps, beam=4, max_branches=1, max_rejected_nodes=100,
                       max_expansions=[1000] * 3, max_work=[1 << 40] * 3, kind_log_prior=[0.0] * 3, region=REGION)


def bind_table():
    b = C.BindTable(0.5)
    for _ in range(5):
        b.count(1, 2, 0, ["kind:quantity"]); b.count(1, 2, 1, ["constant:1"])
        b.count(0, 2, 0, ["kind:quantity"]); b.count(0, 2, 1, ["kind:result"])
        b.count(2, 2, 0, ["kind:result"]); b.count(2, 2, 1, ["constant:2"])
        b.count(3, 1, 0, ["kind:quantity"])
    return b


def acquired():
    es = entries()
    caps = [invocable(e, n) for e, n in zip(es, NAMES)]
    lib = C.Library()
    for e in es:
        lib.add(e)
    table = [[-3.0, 0.0, -3.0], [0.0, -3.0, -3.0], [-3.0, -3.0, 0.0]]
    out = cycle(caps, table, bind_table(), 3)
    assert out["status"] == "reached"
    return caps, lib, out["chains"][0]


def test_acquire_compose_verify_promote_reuse():
    caps, lib, chain = acquired()
    assert len(chain["template"]) == 3
    assert cycle(caps, [[-3.0, 0.0, -3.0]], bind_table(), 1)["status"] != "reached"
    before = len(lib)
    p = C.promote_template(chain["template"], [1, 2], lib, cases(range(10, 40)), domain="integers 10..=39",
                           **BOUNDS)
    assert p["new"] and len(lib) == before + 1 and p["id"] in lib
    prov = p["provenance"]
    assert prov["mode"] == "acquired"
    assert prov["template"] == chain["template_id"]
    assert prov["composed_from"] == [s["op"] for s in chain["template"]]
    assert prov["verification"]["kind"] == "functional test (caller cases)"
    assert prov["verification"]["cases"] == 30 and prov["verification"]["domain"] == "integers 10..=39"
    assert lib.provenance(p["id"]) == prov
    # it computes n(n+1)/2 on fresh inputs, and its entry is the stored program
    assert lib.call(p["id"], [57], 1 << 20, result_bits=4096, work_bits=8192, store_bits=1 << 16)[0] == [1653]
    assert C.capability_id(p["entry"]) == p["id"] == C.capability_id(lib.entry(p["id"]))
    # an identical program is not duplicated
    again = C.promote_template(chain["template"], [1, 2], lib, cases(range(50, 60)), domain="integers 50..=59",
                               **BOUNDS)
    assert (again["id"], again["new"], len(lib)) == (p["id"], False, before + 1)
    # reuse: one invoke step reaches triangular
    tri = invocable(p["entry"], "composed.triangular")
    out = cycle(caps + [tri], [[-3.0, -3.0, -3.0, 0.0]], bind_table(), 1)
    assert out["status"] == "reached"
    best = out["chains"][0]
    assert best["verdict"] == "accept"
    assert best["template"] == [{"kind": "invoke", "op": p["id"], "operands": [{"input": 0}]}]


def test_refusals_leave_the_library_unchanged():
    _, lib, chain = acquired()
    t = chain["template"]
    ids = lib.ids()

    def refused(template, cs, match):
        with pytest.raises(ValueError, match=match):
            C.promote_template(template, [1, 2], lib, cs, domain="d", **BOUNDS)
        assert lib.ids() == ids

    mixed = [dict(s) for s in t]
    mixed[2]["kind"] = "effect"
    refused(mixed, cases(range(10, 20)), "not executable as a program yet")
    bad = [dict(s, operands=list(s["operands"])) for s in t]
    bad[2]["operands"][1] = {"constant": 7}
    refused(bad, cases(range(10, 20)), "constant 7 of 2")
    unknown = [dict(s) for s in t]
    unknown[0]["op"] = "ab" * 32
    refused(unknown, cases(range(10, 20)), "unknown capability")
    arity = [dict(s, operands=list(s["operands"])) for s in t]
    arity[0]["operands"].append({"input": 0})
    refused(arity, cases(range(10, 20)), "3 operands, its capability takes 2")
    wrong = cases(range(10, 20))
    wrong[3]["output"] = -1
    refused(t, wrong, "case 3: expected -1")
    with pytest.raises(TypeError):
        C.promote_template(t, [1, 2], lib, cases(range(10, 20)), domain="d")
    # a one-step template that passes its inputs unchanged is a wrapper of its callee, refused naming it
    mul_id = C.capability_id(entries()[0])
    refused([{"kind": "invoke", "op": mul_id, "operands": [{"input": 0}, {"input": 1}]}],
            [{"inputs": [3, 4], "output": 12}], f"wrapper.*{mul_id}|{mul_id}.*wrapper")


def test_provenance_is_recorded_for_an_existing_program_and_names_the_constants():
    _, lib, chain = acquired()
    # the identical program added directly (no provenance), then promoted: new False, provenance recorded
    first = C.Library()
    for e in entries():
        first.add(e)
    done = C.promote_template(chain["template"], [1, 2], first, cases(range(10, 40)), domain="integers 10..=39",
                              **BOUNDS)
    lib.add(done["entry"])
    assert lib.provenance(done["id"]) is None
    again = C.promote_template(chain["template"], [1, 2], lib, cases(range(10, 40)), domain="integers 10..=39",
                               **BOUNDS)
    assert again["new"] is False and again["id"] == done["id"]
    assert lib.provenance(again["id"]) == again["provenance"] == done["provenance"]
    # an existing record is kept
    other = C.promote_template(chain["template"], [1, 2], lib, cases(range(50, 60)), domain="integers 50..=59",
                               **BOUNDS)
    assert lib.provenance(other["id"])["verification"]["domain"] == "integers 10..=39"
    # the template id is relative to the constants: the constants hash tells them apart
    add_id = C.capability_id(entries()[1])
    one = [{"kind": "invoke", "op": add_id, "operands": [{"input": 0}, {"constant": 0}]}]
    a = C.promote_template(one, [1], lib, [{"inputs": [n], "output": n + 1} for n in range(5)], domain="d", **BOUNDS)
    b = C.promote_template(one, [2], lib, [{"inputs": [n], "output": n + 2} for n in range(5)], domain="d", **BOUNDS)
    assert a["id"] != b["id"] and a["provenance"]["template"] == b["provenance"]["template"]
    assert a["provenance"]["constants"] != b["provenance"]["constants"]


def test_verified_program_graph():
    lib = C.Library()
    source = dict(request="01" * 32, search="term", steps=8, max_steps=20, claim="integer pairs")
    args = dict(acquisition=source, domain="non-negative integers", **BOUNDS)
    entry = entries()[1]
    with pytest.raises(ValueError, match="case"):
        C.promote_program(entry, lib, [dict(inputs=[2, 3], output=6)], **args)
    assert len(lib) == 0
    result = C.promote_program(entry, lib, [dict(inputs=[2, 3], output=5)], **args)
    record = lib.provenance(result["id"])
    assert result["new"] and result["provenance"] == record
    assert record["acquisition"] == source and record["bounds"] == BOUNDS
    assert record["verification"]["cases"] == 1
    assert len(record["record_id"]) == 64
