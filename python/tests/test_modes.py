"""Labelled execution from Python (qlm.capabilities.ModeExecutor): the parity fixture exported by q-lm
mid/export_rust_modes.py (four acquired capabilities, 495 calls under five configurations) reproduced through the
binding, call by call and report by report; the mode names are one vocabulary with the working graph's provenance;
error cases and limits. Self-contained: the fixture is in the repository."""
import json
import os

import pytest

from qlm import capabilities as C
from qlm import graph as G

FIX = os.path.join(os.path.dirname(__file__), "../../crates/qlm-synth/tests/fixtures/modes_parity.json")
BOUNDS = dict(result_bits=256, work_bits=512, store_bits=1 << 20)
WORK = 1 << 40  # per call; every acquired call is also bounded by its step contract


@pytest.fixture(scope="module")
def doc():
    return json.load(open(FIX))


def executor(doc, cf, **over):
    kw = dict(proofs=cf["proofs"], contract=cf["contract"], **BOUNDS)
    kw.update(over)
    return C.ModeExecutor(doc["capabilities"], cf["callables"], cf["order"], **kw)


def nonzero(counts):
    return {k: v for k, v in counts.items() if v}


def test_the_labels():
    assert C.EXECUTION_MODES == ("supplied", "acquired", "verified", "unverified-native")


def test_every_execution_label_is_a_graph_provenance():
    g = G.Graph.typed(max_nodes=16, max_edges=4)
    for m in C.EXECUTION_MODES:
        n = g.add_node("result", mode=m, op="x")
        assert g.provenance(n)["mode"] == m


def test_the_parity_fixture_is_reproduced(doc):
    configs = checked = 0
    for cf in doc["configs"]:
        ex = executor(doc, cf)
        assert ex.order() == cf["order"]
        for name, args, mode, value in cf["calls"]:
            got, values = ex.call(name, args, WORK)
            assert got == mode, (name, args, cf["order"])
            assert (values[0] if values is not None else None) == value, (name, args)
            checked += 1
        r, want = ex.report(), cf["report"]
        assert set(r["calls"]) == set(C.EXECUTION_MODES) | {"refused"}
        assert nonzero(r["calls"]) == want["calls"], cf["order"]
        assert nonzero(r["distinct"]) == want["distinct"], cf["order"]
        for k in ("acquired_steps", "acquired_max_steps", "distinct_beyond_own_contract"):
            assert r[k] == want[k], (k, cf["order"])
        assert sum(r["calls"].values()) == len(cf["calls"])
        configs += 1
    assert (configs, checked) == (5, 495)


def test_a_library_object_serves_as_the_capabilities(doc):
    lib = C.Library()
    for entry in doc["capabilities"].values():
        e = dict(entry)
        e.pop("dependencies")
        lib.add(json.dumps(e))
    cf = doc["configs"][0]
    a, b = C.ModeExecutor(lib, cf["callables"], cf["order"], proofs=[], contract=None, **BOUNDS), executor(doc, cf)
    for name, args, _, _ in cf["calls"][:40]:
        assert a.call(name, args, WORK) == b.call(name, args, WORK)
    assert a.report() == b.report()


def test_served_and_repeats(doc):
    ex = executor(doc, doc["configs"][0])
    assert ex.call("mul", [6, 7], WORK) == ("acquired", [42])
    assert ex.call("mul", [6, 7], WORK) == ("acquired", [42])
    assert ex.call("tri", [4], WORK) == ("refused", None)
    r = ex.report()
    assert nonzero(r["calls"]) == {"acquired": 2, "refused": 1} and nonzero(r["distinct"]) == {"acquired": 1, "refused": 1}
    assert ex.served() == [("mul", [6, 7], "acquired", [42], False), ("tri", [4], "refused", None, False)]


def test_audit_finds_agreement_and_disagreement(doc):
    cf = next(c for c in doc["configs"] if c["order"][0] == "unverified-native")
    ex = executor(doc, cf)
    ex.call("mul", [9000, 2], WORK)
    ex.call("rem", [17, 5], WORK)
    wide = dict(base=64, per_unit=64, max=1 << 26)
    assert ex.audit(10, wide, WORK) == (2, [])
    assert ex.audit(1, wide, WORK) == (1, [])
    with pytest.raises(ValueError, match="work"):
        ex.audit(10, wide, 1)


def test_big_integers_cross_exactly(doc):
    ex = executor(doc, doc["configs"][0])
    assert ex.call("add", [2 ** 100, 1], WORK) == ("supplied", [2 ** 100 + 1])


@pytest.mark.parametrize("order,match", [
    ([], "no mode"),
    (["supplied", "supplied"], "twice"),
    (["native"], "unknown mode"),
    (["supplied", "verified"], "no proof"),
    (["supplied", "unverified-native"], "native"),
])
def test_executors_that_cannot_be_made(doc, order, match):
    cf = doc["configs"][0]  # no proofs, no native primitives
    with pytest.raises(ValueError, match=match):
        C.ModeExecutor(doc["capabilities"], cf["callables"], order, proofs=[], contract=None, **BOUNDS)


def test_malformed_declarations(doc):
    cf = doc["configs"][0]
    caps = cf["callables"]
    mk = lambda callables, **kw: C.ModeExecutor(doc["capabilities"], callables, ["supplied", "acquired"],
                                                **{**dict(proofs=[], contract=None, **BOUNDS), **kw})
    with pytest.raises(ValueError, match="twice"):
        mk(caps + [caps[0]])
    with pytest.raises(ValueError, match="unknown ALU operation"):
        mk([dict(name="x", supplied="POW", acquired=None, native=None)])
    with pytest.raises(ValueError, match="missing `native`"):
        mk([dict(name="x", supplied="ADD", acquired=None)])
    with pytest.raises(ValueError, match="not in the library"):
        mk([dict(name="x", supplied=None, acquired="0" * 64, native=None)])
    acquired = next(c["acquired"] for c in caps if c["acquired"])
    with pytest.raises(ValueError, match="both supplied and acquired"):
        mk([dict(name="x", supplied="ADD", acquired=acquired, native=None)])
    with pytest.raises(ValueError, match="per_unit"):
        mk(caps, contract=dict(base=1, max=2))
    # a unary primitive has no program form (T1.2b): refused when the executor is made, not at a call
    for op in ("NEG", "NOT"):
        with pytest.raises(ValueError, match=f"primitive {op} has no program form"):
            mk([dict(name="x", supplied=op, acquired=None, native=None)])
    with pytest.raises(TypeError):
        C.ModeExecutor(doc["capabilities"], caps, ["supplied"], proofs=[], contract=None, result_bits=8, work_bits=8)


def test_call_errors_and_limits(doc):
    ex = executor(doc, doc["configs"][0])
    with pytest.raises(ValueError, match="no callable"):
        ex.call("pow", [1, 2], WORK)
    with pytest.raises(ValueError, match="work"):
        ex.call("mul", [12, 30], 3)
    assert sum(ex.report()["calls"].values()) == 0, "a spent call leaves no trace"
    assert ex.call("mul", [12, 30], WORK) == ("acquired", [360])
    assert ex.call("mul", [9000, 2], WORK) == ("refused", None), "outside its own contract, nothing substituted"
    small = executor(doc, doc["configs"][0], result_bits=8, work_bits=16)
    assert small.call("add", [200, 100], WORK) == ("refused", None), "outside the ALU's number limits"


def test_step_allowance():
    c = dict(base=6, per_unit=4, max=100)
    assert C.step_allowance(c, []) == 6
    assert C.step_allowance(c, [3, -4]) == 34
    assert C.step_allowance(c, [1000]) == 100
    assert C.step_allowance(dict(c, max=2 ** 64 - 1), [2 ** 70]) == 2 ** 64 - 1
    with pytest.raises(ValueError, match="max"):
        C.step_allowance(dict(base=1, per_unit=1), [1])
