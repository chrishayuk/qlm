"""Per-step execution records of a capability call (qlm.capabilities.trace_call, Library.trace): the traced call's
results equal the untraced call's; replaying the records' writes from ``initial`` gives ``final`` (checked here,
independently of the engine's replay); register snapshots are opt-in and equal a step-by-step reconstruction; the
trace-bits bound ends the trace explicitly and bounds the output; a nested call's inner steps are not recorded;
determinism. Self-contained: the frozen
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
RECORD_FIELDS = {"index", "instr", "op", "reads", "writes", "error"}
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
    assert t["final"] == t["replayed"]
    assert t["final"][output(lib, name)] == results[0]
    # by default no register file per step: the records, plus initial and final only
    assert t["snapshots"] == [] and all(set(r) == RECORD_FIELDS for r in recs)
    # replaying the recorded writes from the initial registers gives the final ones
    assert apply_writes(t["initial"], recs) == t["final"]


def apply_writes(initial, recs, every=0):
    """The registers after the records' writes, committed in order to a copy of `initial` (this test's own
    reconstruction); with `every` = k > 0, also the registers after every k-th step as snapshots are laid out."""
    regs, snaps = list(initial), []
    for r in recs:
        for site, v in r["writes"]:
            assert site.startswith("r"), "no memory writes in these operations"
            regs[int(site[1:])] = v
        if every and (r["index"] + 1) % every == 0:
            snaps.append({"after": r["index"], "registers": list(regs)})
    return (regs, snaps) if every else regs


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("name,args", CASES)
def test_snapshots_are_a_step_by_step_reconstruction(lib, name, args, k):
    e = entry(lib, name)
    plain = C.trace_call(e, args, WORK, trace_bits=1 << 30, **B)
    t = C.trace_call(e, args, WORK, trace_bits=1 << 30, snapshots=k, **B)
    assert t["records"] == plain["records"] and t["final"] == plain["final"]
    regs, snaps = apply_writes(t["initial"], t["records"], every=k)
    assert t["snapshots"] == snaps and len(snaps) == len(t["records"]) // k
    if k == 1:
        assert snaps[-1]["registers"] == regs == t["final"]


def test_output_is_bounded_by_the_trace_bits(lib):
    """Without snapshots the result grows with the records, not with registers x steps."""
    e = entry(lib, "program.josephus")
    t = C.trace_call(e, [40, 3], WORK, trace_bits=1 << 30, **B)
    s = C.trace_call(e, [40, 3], WORK, trace_bits=1 << 30, snapshots=1, **B)
    n_regs, n_steps = len(t["initial"]), len(t["records"])
    assert len(s["snapshots"]) == n_steps
    assert sum(len(r["reads"]) + len(r["writes"]) for r in t["records"]) <= 3 * n_steps
    assert len(repr(t)) < len(repr(s)) and len(repr(s)) - len(repr(t)) >= n_steps * n_regs


def test_library_trace_is_trace_call(lib):
    L = C.Library()
    i = L.add(entry(lib, "arithmetic.multiply"))
    a = L.trace(i, [4, 5], WORK, trace_bits=1 << 30, **B)
    b = C.trace_call(entry(lib, "arithmetic.multiply"), [4, 5], WORK, trace_bits=1 << 30, **B)
    # the library stores the canonical form (registers renumbered): the same computation, step for step
    assert a["results"] == b["results"] == L.call(i, [4, 5], WORK, **B)[0]
    assert a["status"] == "halted" and a["steps_used"] == b["steps_used"] and a["work_used"] == b["work_used"]
    assert [r["op"] for r in a["records"]] == [r["op"] for r in b["records"]]
    assert a["final"] == a["replayed"] == apply_writes(a["initial"], a["records"])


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
        assert t["final"] == t["replayed"] == apply_writes(t["initial"], t["records"])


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
