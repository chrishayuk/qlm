"""Acquisition and merging in-process (``qlm.capabilities.acquire``, ``qlm.capabilities.merge``) against the
``qlm-synth`` binary, on the recorded requests of ``crates/qlm-synth/tests/fixtures/requests.json`` (graph search,
calls, the capability store, a spent budget, term search, stages; and two merges). Each result equals the
binary's recorded stdout and, when a binary is at hand (``QLM_SYNTH``, else ``target/release/qlm-synth`` if
built), its live stdout, the wall-clock field ``secs`` excluded. No research data needed.

    python -m pytest python/tests/test_acquire.py
"""
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

from qlm.capabilities import acquire, merge

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "crates/qlm-synth/tests/fixtures/requests.json").read_text())
REQUESTS = {r["name"]: r for r in FIXTURE["requests"]}


def binary():
    path = os.environ.get("QLM_SYNTH") or str(ROOT / "target/release/qlm-synth")
    return path if os.path.exists(path) else None


def no_secs(v):
    if isinstance(v, dict):
        return {k: no_secs(x) for k, x in v.items() if k != "secs"}
    if isinstance(v, list):
        return [no_secs(x) for x in v]
    return v


@pytest.mark.parametrize("name", sorted(REQUESTS))
def test_acquire_equals_the_recorded_binary_output(name):
    got = acquire(REQUESTS[name]["request"])
    assert isinstance(got["secs"], float)
    assert no_secs(got) == REQUESTS[name]["expected"]


@pytest.mark.parametrize("name", sorted(REQUESTS))
def test_acquire_equals_the_live_binary(name):
    exe = binary()
    if exe is None:
        pytest.skip("no qlm-synth binary built")
    req = REQUESTS[name]["request"]
    p = subprocess.run([exe, "-"], input=json.dumps(req), capture_output=True, text=True, timeout=120, check=True)
    assert no_secs(acquire(req)) == no_secs(json.loads(p.stdout))


@pytest.mark.parametrize("i", range(len(FIXTURE["merges"])))
def test_merge_equals_the_recorded_and_the_live_binary(i):
    m = FIXTURE["merges"][i]
    got = merge(m["documents"])
    assert got == m["expected"]
    exe = binary()
    if exe is None:
        return
    with tempfile.TemporaryDirectory() as d:
        files = []
        for j, doc in enumerate(m["documents"]):
            files.append(os.path.join(d, f"{j}.json"))
            Path(files[-1]).write_text(json.dumps(doc))
        p = subprocess.run([exe, "merge", *files], capture_output=True, text=True, timeout=120, check=True)
    assert got == json.loads(p.stdout)


def test_a_merged_store_serves_an_acquisition():
    lib = REQUESTS["graph_calling_an_operation"]["request"]["library"]
    store = merge([{"library": lib}])
    req = dict(REQUESTS["graph_calling_an_operation"]["request"], capabilities=store["capabilities"],
               library=[{"capability": store["ids"][0]}])
    assert acquire(req)["found"]


def test_errors_are_value_errors():
    good = REQUESTS["graph"]["request"]
    for bad in ([1, 2], dict(good, surprise=1), {k: v for k, v in good.items() if k != "plan"},
                dict(good, ops=["NOPE"]), dict(good, time_limit_secs=-1)):
        with pytest.raises(ValueError):
            acquire(bad)
    with pytest.raises(ValueError):
        merge([{"library": [{"frame": {}}]}])
    with pytest.raises(TypeError):
        acquire({"not": object()})


def test_a_spent_budget_is_a_result():
    got = acquire(REQUESTS["graph_out_of_budget"]["request"])
    assert got["found"] is False and got["program"] is None
    assert {q["status"] for q in got["queries"]} == {"out_of_budget"}


def long_request(secs):
    """A search that would run for a very long time, stopped by its own time limit."""
    req = json.loads(json.dumps(REQUESTS["graph"]["request"]))
    req["plan"].update(max_nodes=9, max_expansions_per_query=1 << 50, max_steps_per_query=1 << 60)
    for i, e in enumerate(req["pool"]):
        e["output"] = 7919 * (i + 3) * (i + 5) - 1
    req["time_limit_secs"] = secs
    return req


def test_the_time_limit_cancels_and_the_gil_is_released():
    ticks, out = [0], {}
    t = threading.Thread(target=lambda: out.update(acquire(long_request(0.5))))
    t0 = time.time()
    t.start()
    while t.is_alive():
        ticks[0] += 1
        time.sleep(0.01)
    t.join()
    assert time.time() - t0 < 30
    assert out["found"] is False and out["queries"][-1]["status"] == "cancelled"
    assert ticks[0] >= 10, "the main thread did not run while the engine searched"
