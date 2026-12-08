"""Per-step execution records of a capability call (qlm.capabilities.trace_call, Library.trace): the traced call's
results equal the untraced call's; replaying the records' writes from ``initial`` gives ``final`` (checked here,
independently of the engine's replay); register snapshots are opt-in and equal a step-by-step reconstruction; the
trace-bits bound ends the trace explicitly and bounds the output; a nested call's inner steps are not recorded;
determinism. Requirement 10: the operations that read memory, traced with a caller memory (and window), equal the
untraced call on the same memory, record their memory reads at memory sites ("[i]", never "r<i>"), and replay. Self-contained: the frozen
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


# Requirement 10: every library operation that reads memory, on a small valid input (memory, args, result).
MEMORY_CASES = [
    ("sequence.length", [3, 1, 4, 1, 5], [5], 5),
    ("sequence.element_at", [3, 1, 4, 1, 5], [2, 5], 4),
    ("logic.all", [1, 1, 0, 1], [4], 0),
    ("logic.any", [0, 0, 1, 0], [4], 1),
    ("graph.successor", [2, 0, 3, 1], [1, 4], 0),
    ("graph.tree_root", [0, 0, 1, 1, 3], [4, 5], 0),
    ("program.read_var", [9, 8, 7], [1, 3], 8),
    ("program.assign_const", [5, 6, 7, 8], [1, 4, 2, 42], 7),
    ("program.apply_twice", [2, 0, 3, 1], [1, 4], 2),
]


def memory_reads(recs):
    return [(site, v) for r in recs for site, v in r["reads"] if not site.startswith("r")]


def test_the_memory_cases_are_every_memory_reader(lib):
    readers = {n for n, c in lib.items() if c["operation"]["interface"].get("memory", "none") != "none"}
    assert readers == {c[0] for c in MEMORY_CASES}


@pytest.mark.parametrize("name,memory,args,expected", MEMORY_CASES)
def test_memory_readers_traced_equal_untraced_and_replay(lib, name, memory, args, expected):
    e = entry(lib, name)
    results, steps, allowance = C.call_operation(e, args, WORK, memory=memory, **B)
    assert results == [expected]
    t = C.trace_call(e, args, WORK, trace_bits=1 << 30, memory=memory, **B)
    assert t["status"] == "halted" and t["error"] is None
    assert t["results"] == results and t["work_used"] == steps and t["allowance"] == allowance
    assert t["memory"] == memory and t["window"] is None
    recs = t["records"]
    assert recs[-1]["op"] == "HALT" and all(r["error"] is None for r in recs)
    assert t["final"] == t["replayed"] == apply_writes(t["initial"], recs)
    # memory sites are "[i]", registers "r<i>"; each memory read is the cell the memory holds, after its address
    for r in recs:
        for site, v in r["reads"]:
            assert site.startswith("r") or (site.startswith("[") and site.endswith("]"))
            if site.startswith("["):
                assert v == memory[int(site[1:-1])]
        if r["op"] == "READ":
            (a_site, a), (m_site, _) = r["reads"]
            assert a_site.startswith("r") and m_site == f"[{a}]"
    if any(r["op"] == "READ" for r in recs):
        assert memory_reads(recs)


def test_memory_with_a_window_and_snapshots(lib):
    e = entry(lib, "sequence.element_at")
    mem, window = [3, 1, 4, 1, 5], (1, 2, 2)  # the cells 1 and 3, at window addresses 0 and 1
    untraced = C.call_operation(e, [1, 2], WORK, memory=mem, window=window, **B)
    t = C.trace_call(e, [1, 2], WORK, trace_bits=1 << 30, memory=mem, window=window, snapshots=1, **B)
    assert t["results"] == untraced[0] == [1]
    assert memory_reads(t["records"]) == [("[1]", 1)], "the window's address, not the memory's"
    assert t["window"] == window and t["memory"] == mem
    # memory is read-only: stated once at the top level; snapshots hold registers
    regs, snaps = apply_writes(t["initial"], t["records"], every=1)
    assert t["snapshots"] == snaps and regs == t["final"] == t["replayed"]
    # a read outside the window is a recorded failure
    f = C.trace_call(e, [2, 2], WORK, trace_bits=1 << 30, memory=mem, window=window, **B)
    assert f["status"] == "failed" and "OutsideWindow" in f["error"] and f["final"] == f["replayed"]


def test_library_trace_with_memory(lib):
    L = C.Library()
    i = L.add(entry(lib, "graph.tree_root"))
    mem = [0, 0, 1, 1, 3]
    a = L.trace(i, [4, 5], WORK, trace_bits=1 << 30, memory=mem, **B)
    assert a["results"] == L.call(i, [4, 5], WORK, memory=mem, **B)[0] == [0]
    assert a["final"] == a["replayed"] and memory_reads(a["records"]) == [("[4]", 3), ("[3]", 1), ("[1]", 0), ("[0]", 0)]


def test_memory_refusals(lib):
    e = entry(lib, "sequence.element_at")
    mem = [3, 1, 4, 1, 5]
    for kw in ({}, {"window": (0, 1, 2)}):  # no memory; a window without memory
        with pytest.raises(ValueError):
            C.trace_call(e, [0, 5], WORK, trace_bits=1 << 30, **kw, **B)
    with pytest.raises(ValueError, match="NoMemory"):
        C.call_operation(e, [0, 5], WORK, **B)
    for window in [(1, 2, 3), (-1, 1, 2), (4, -1, 6)]:  # reaching outside the memory
        with pytest.raises(ValueError, match="WindowOutsideMemory"):
            C.trace_call(e, [0, 5], WORK, trace_bits=1 << 30, memory=mem, window=window, **B)
    with pytest.raises(ValueError, match="WindowLength"):
        C.trace_call(e, [0, 5], WORK, trace_bits=1 << 30, memory=mem, window=(0, 1, -1), **B)
    small = dict(B, store_bits=8)  # the memory is bounded by store_bits
    with pytest.raises(ValueError, match="SizeExceeded"):
        C.trace_call(e, [0, 5], WORK, trace_bits=1 << 30, memory=mem, **small)
