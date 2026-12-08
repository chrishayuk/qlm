"""Per-step execution records of a capability call (qlm.capabilities.trace_call, Library.trace): the traced call's
results equal the untraced call's; replaying the records reproduces the final store; the trace-bits bound ends the
trace explicitly; a nested call's inner steps are not recorded; determinism. Self-contained: the frozen
MID-CURRICULUM-001 library is a repository fixture.

    python -m pytest python/tests/test_trace.py
"""
import json
import os

import pytest

from qlm import capabilities as C

FIX = os.path.join(os.path.dirname(__file__), "../../crates/qlm-synth/tests/fixtures/curriculum001-library.json")
B = dict(result_bits=4096, work_bits=8192, store_bits=1 << 16)
WORK = 1 << 20
CASES = [("arithmetic.multiply", [6, 7]), ("arithmetic.triangular", [9]), ("arithmetic.abs_diff", [3, 11]),
         ("arithmetic.quotient", [17, 5]), ("program.josephus", [7, 3]), ("logic.if_then_else", [1, 4, 9])]


@pytest.fixture(scope="module")
def lib():
    return json.load(open(FIX))["capabilities"]


def entry(lib, name):
    return json.dumps(lib[name]["operation"])


def output(lib, name):
    return lib[name]["operation"]["interface"]["output"]


@pytest.mark.parametrize("name,args", CASES)
def test_traced_equals_untraced_and_replays(lib, name, args):
    e = entry(lib, name)
    results, steps, allowance = C.call_operation(e, args, WORK, **B)
    t = C.trace_call(e, args, WORK, trace_bits=1 << 30, **B)
    assert t["status"] == "halted" and t["error"] is None
    assert t["results"] == results
    assert t["allowance"] == allowance and t["work_used"] == steps
    recs = t["records"]
    assert [r["index"] for r in recs] == list(range(len(recs))) and len(recs) == t["steps_used"]
    assert recs[-1]["op"] == "HALT" and all(r["error"] is None for r in recs)
    # the registers after the last record are the final store, and the engine's replay reproduces them
    assert recs[-1]["registers"] == t["final"] == t["replayed"]
    assert t["final"][output(lib, name)] == results[0]
    # each record's registers are the previous ones with its writes applied
    regs = list(t["initial"])
    for r in recs:
        for site, v in r["writes"]:
            regs[int(site[1:])] = v
        assert r["registers"] == regs
        assert r["memory"] == []


def test_library_trace_is_trace_call(lib):
    L = C.Library()
    i = L.add(entry(lib, "arithmetic.multiply"))
    a = L.trace(i, [4, 5], WORK, trace_bits=1 << 30, **B)
    b = C.trace_call(entry(lib, "arithmetic.multiply"), [4, 5], WORK, trace_bits=1 << 30, **B)
    # the library stores the canonical form (registers renumbered): the same computation, step for step
    assert a["results"] == b["results"] == L.call(i, [4, 5], WORK, **B)[0]
    assert a["status"] == "halted" and a["steps_used"] == b["steps_used"] and a["work_used"] == b["work_used"]
    assert [r["op"] for r in a["records"]] == [r["op"] for r in b["records"]]
    assert a["records"][-1]["registers"] == a["final"] == a["replayed"]


def test_a_nested_call_is_one_literal_write(lib):
    op = lib["program.josephus"]["operation"]
    assert op["operations"], "the fixture entry calls operations"
    t = C.trace_call(entry(lib, "program.josephus"), [7, 3], WORK, trace_bits=1 << 30, **B)
    calls = [r for r in t["records"] if r["op"] == "WRITE" and "#" in r["instr"]]
    assert calls, "a call's result enters as WRITE of a literal"
    for r in calls:
        assert r["reads"] == [] and len(r["writes"]) == 1
    # the callee's steps are counted in work, not recorded
    assert t["work_used"] > len(t["records"]) - 1


def test_the_trace_bound_ends_the_trace_explicitly(lib):
    e = entry(lib, "arithmetic.multiply")
    full = C.trace_call(e, [6, 7], WORK, trace_bits=1 << 30, **B)
    for bits in (0, 64, 2000):
        t = C.trace_call(e, [6, 7], WORK, trace_bits=bits, **B)
        assert t["status"] == "trace_full" and t["results"] is None
        assert "TraceFull" in t["error"] and str(bits) in t["error"]
        n = len(t["records"])
        assert n < len(full["records"]) and t["records"] == full["records"][:n]
        assert t["final"] == t["replayed"] == (t["records"][-1]["registers"] if n else t["initial"])


def test_failures_are_recorded_or_refused(lib):
    e = entry(lib, "arithmetic.multiply")
    t = C.trace_call(e, [6, 7], 3, trace_bits=1 << 30, **B)  # the aggregate work bound
    assert t["status"] == "failed" and t["results"] is None and "Work" in t["error"]
    with pytest.raises(ValueError):
        C.trace_call(e, [6], WORK, trace_bits=1 << 30, **B)  # wrong argument count
    with pytest.raises(ValueError):
        C.trace_call(entry(lib, "sequence.length"), [0], WORK, trace_bits=1 << 30, **B)  # reads memory
    with pytest.raises(TypeError):
        C.trace_call(e, [6, 7], WORK, **B)  # the trace bound is required


def test_deterministic(lib):
    e = entry(lib, "program.josephus")
    a, b = (C.trace_call(e, [9, 2], WORK, trace_bits=1 << 30, **B) for _ in range(2))
    assert a == b
