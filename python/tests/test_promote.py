"""Promotion from Python (qlm.capabilities.promote_template, R12): compose -> verify (functional) -> promote. The
template is triangular from multiply, add and quotient in three steps, as the cycle found it. The cycle itself, and a
promoted capability reused by it in one step, are tested in Rust (`crates/qlm-block/tests/cycle_promote.rs`).
Verification cases come from the test's own reference, n(n+1)/2."""
import json
import os

import pytest

from qlm import capabilities as C

FIX = os.path.join(os.path.dirname(__file__), "../../crates/qlm-synth/tests/fixtures/curriculum001-library.json")
BOUNDS = dict(work=1 << 16, store_bits=1 << 16, result_bits=4096, work_bits=8192, max_steps=1 << 30)
NAMES = ["arithmetic.multiply", "arithmetic.add", "arithmetic.quotient"]


#: The content id of `template()`, as the cycle that found it named it.
TEMPLATE_ID = "88afc197a8664ae38f2d70d4c71306c05ce105ea13e01811479f00e264d14a48"


def entries():
    lib = json.load(open(FIX))["capabilities"]
    return [json.dumps(lib[n]["operation"]) for n in NAMES]


def cases(ns):
    return [{"inputs": [n], "output": n * (n + 1) // 2} for n in ns]


def template():
    """n * (n + 1) / 2: constants 1 and 2, steps add, multiply, quotient."""
    multiply, add, quotient = (C.capability_id(e) for e in entries())
    return [
        {"kind": "invoke", "op": add, "operands": [{"input": 0}, {"constant": 0}]},
        {"kind": "invoke", "op": multiply, "operands": [{"input": 0}, {"step": 0, "output": 0}]},
        {"kind": "invoke", "op": quotient, "operands": [{"step": 1, "output": 0}, {"constant": 1}]},
    ]


def library():
    lib = C.Library()
    for e in entries():
        lib.add(e)
    return lib


def test_compose_verify_promote():
    lib = library()
    before = len(lib)
    p = C.promote_template(template(), [1, 2], lib, cases(range(10, 40)), domain="integers 10..=39",
                           **BOUNDS)
    assert p["new"] and len(lib) == before + 1 and p["id"] in lib
    prov = p["provenance"]
    assert prov["mode"] == "acquired"
    assert prov["template"] == TEMPLATE_ID
    assert prov["composed_from"] == [s["op"] for s in template()]
    assert prov["verification"]["kind"] == "functional test (caller cases)"
    assert prov["verification"]["cases"] == 30 and prov["verification"]["domain"] == "integers 10..=39"
    assert lib.provenance(p["id"]) == prov
    # it computes n(n+1)/2 on fresh inputs, and its entry is the stored program
    assert lib.call(p["id"], [57], 1 << 20, result_bits=4096, work_bits=8192, store_bits=1 << 16)[0] == [1653]
    assert C.capability_id(p["entry"]) == p["id"] == C.capability_id(lib.entry(p["id"]))
    # an identical program is not duplicated
    again = C.promote_template(template(), [1, 2], lib, cases(range(50, 60)), domain="integers 50..=59",
                               **BOUNDS)
    assert (again["id"], again["new"], len(lib)) == (p["id"], False, before + 1)


def test_refusals_leave_the_library_unchanged():
    lib, t = library(), template()
    ids = lib.ids()

    def refused(steps, cs, match):
        with pytest.raises(ValueError, match=match):
            C.promote_template(steps, [1, 2], lib, cs, domain="d", **BOUNDS)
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
    lib = library()
    # the identical program added directly (no provenance), then promoted: new False, provenance recorded
    first = library()
    done = C.promote_template(template(), [1, 2], first, cases(range(10, 40)), domain="integers 10..=39",
                              **BOUNDS)
    lib.add(done["entry"])
    assert lib.provenance(done["id"]) is None
    again = C.promote_template(template(), [1, 2], lib, cases(range(10, 40)), domain="integers 10..=39",
                               **BOUNDS)
    assert again["new"] is False and again["id"] == done["id"]
    assert lib.provenance(again["id"]) == again["provenance"] == done["provenance"]
    # an existing record is kept
    other = C.promote_template(template(), [1, 2], lib, cases(range(50, 60)), domain="integers 50..=59",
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
