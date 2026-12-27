"""Bounded Token graph reads through the bindings.

    QLM_HOME=~/.cache/qlm QLM_OFFLINE=1 python python/tests/test_token_graph.py

Two parts. general(): the behaviour of the reads on a small native model the test writes (test_native_write.written); it needs
no checkpoint. historical(): the same reads against the pre-migration array implementation on the historical bc and
fr checkpoints; it leaves with them.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import qlm
from test_native_write import V, written

# 5cd4f92d, macOS arm64. Each trace includes the raw logits, routes and
# scored/unscored history. Each continuation includes every token and score.
ARRAY_REFERENCE = {
    "bc": (
        "32ac7e6b53c6f3bbb8c84ab6d9a0c26b81848309589e36ad13ff3ff39128d99d",
        "5e4a21791bb8147bd589c5ca4612b0e43be59842f70d5e6c6eae465a9bd50e5a",
    ),
    "fr": (
        "da163e1993b0ba15526019d92af19545011ea5219aa764daa82ad198885317bc",
        "567e67969f2875fdbd6fa69c4389a585c6b8aa6f334e043b95cd5d1757f02401",
    ),
}
FAILS = []


def digest(data):
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def raises(f, what):
    try:
        f()
    except ValueError:
        check(True, what)
        return
    check(False, what)


def trace(eng, ids, **path):
    s = eng.session(**path)
    out = []
    for i, y in enumerate(ids):
        z, r = s.next_logits()
        out.append((z.tobytes(), r))
        (s.push_unscored if i % 3 == 2 else s.push)(y)
    return out, s.history()


def greedy(eng, prompt, steps, **path):
    s = eng.story_session(len(prompt) + steps, **path)
    for y in prompt:
        s.push_unscored(y)
    out = []
    for _ in range(steps):
        lp = s.next_log_probs()
        y = int(np.argmax(lp))
        out.append((y, s.push(y)))
    return out


REVISION = "5cd4f92d035c6fe7a940428cdc7b5d0e39f0eeb3"


def array_digests():
    """Run only in a child process importing the frozen engine."""
    root = Path(os.environ["QLM_ARRAY_REFERENCE"]).resolve()
    if qlm.ENGINE_REVISION != REVISION or not Path(qlm.ENGINE_BINARY).resolve().is_relative_to(root):
        raise RuntimeError(f"expected isolated {REVISION}, got {qlm.ENGINE_REVISION}")
    results = {}
    for name in ARRAY_REFERENCE:
        model = qlm.load(name, offline=True)
        ids = list(model.encode("the dog wanted to play with the cat , so the dog ran to the park ."))
        prompt = model.encode("once upon a time")[:4]
        rows, history = trace(model.engine, ids, read_path="array")
        results[name] = [
            digest([[(row.hex(), route) for row, route in rows], history]),
            digest(greedy(model.engine, prompt, 200, read_path="array")),
        ]
    return results


def references():
    source = os.environ.get("QLM_ARRAY_REFERENCE")
    pinned = (sys.platform, platform.machine()) == ("darwin", "arm64")
    if not source:
        if pinned:
            return ARRAY_REFERENCE
        raise RuntimeError("set QLM_ARRAY_REFERENCE to the frozen array build (docs/architecture/state.md)")
    env = dict(os.environ, PYTHONPATH=str(Path(source).resolve()), QLM_OFFLINE="1")
    response = subprocess.check_output(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--array-reference"],
        env=env, timeout=240, text=True,
    )
    baseline = {k: tuple(v) for k, v in json.loads(response).items()}
    print("array reference", REVISION, platform.system(), platform.machine(), baseline)
    if set(baseline) != set(ARRAY_REFERENCE) or (pinned and baseline != ARRAY_REFERENCE):
        raise RuntimeError("missing or changed frozen array reference")
    return baseline


def check_batch(eng, ids):
    seq = list(ids[:6])
    routes = eng.run(seq)["routes"]
    valid = ("explicit", routes)
    check(eng.run(seq, valid)["logits"].tobytes() == eng.run(seq)["logits"].tobytes(),
          "supplied graph routes replay the full distribution")
    for node in (-1, 0, 1):
        supplied = list(routes)
        supplied[2] = [(node, 0.75)]
        row = eng.run(seq, ("explicit", supplied))
        edited = seq[:2] + list(reversed(seq[2:]))
        check(row["routes"][2] == supplied[2] and row["logits"][:3].tobytes()
              == eng.run(edited, ("explicit", supplied))["logits"][:3].tobytes(),
              f"visible slot {node} is independent of the suffix")
    for node, weight in [(2, 1.0), (4, 0.0), (-2, 0.1), (0, float("nan")), (0, -0.5)]:
        bad = list(routes)
        bad[2] = [(node, weight)]
        policy = ("explicit", bad)
        raises(lambda: eng.run(seq, policy), "invalid supplied slot")
        raises(lambda: eng.replay(seq, [("route", 2, bad[2])]), "invalid route edit")
        for f in (eng.role_inputs, eng.role_features):
            raises(lambda: f(seq, policy), "invalid role route")
        for f in (eng.states, eng.evaluate, eng.slot_sweep):
            raises(lambda: f([seq, seq], [valid, policy]), "invalid second sentence")
    replace = ("route", 2, [(0, 0.25)])
    edit = ("weight", 2, 0, 0.5)
    combined = eng.replay(seq, [replace, edit])
    direct = eng.replay(seq, [("route", 2, [(0, 0.5)])])
    check(combined["logp"].tobytes() == direct["logp"].tobytes(), "edit the replacement slot")
    raises(lambda: eng.replay(seq, [replace, ("route", 2, []), edit]), "removed slot")
    raises(lambda: eng.run(seq, ("explicit", routes[:-1])), "a missing supplied row")


def general():
    """On a small native model: routes, replay, refusals and budgets."""
    tmp = tempfile.mkdtemp(prefix="qlm-token-graph-")
    try:
        eng = qlm.load(written(tmp)).engine
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ids = [(i * 5 + i // 4) % V for i in range(17)]
    check(len(set(ids)) == V, "native: every word of the model is used")
    check_batch(eng, ids)
    g = trace(eng, ids, read_path="graph", max_tokens=len(ids))
    check(g == trace(eng, ids, read_path="graph", max_tokens=len(ids)), "native: cold replay is identical")
    check(g == trace(eng, ids, max_tokens=len(ids)), "native: the default path is the graph")
    rows, _ = g
    check(all(np.all(np.isfinite(np.frombuffer(z))) for z, _ in rows), "native: finite logits")
    check(len({z for z, _ in rows}) > 1 and any(route for _, route in rows),
          "native: the rows differ and something is read")
    batch = eng.run(ids)
    check(all(z == batch["logits"][t].tobytes() and r == batch["routes"][t] for t, (z, r) in enumerate(rows)),
          "native: the session's logits and routes are the batch run's")
    s = eng.session(max_tokens=len(ids))
    check(s.read_path == "graph" and s.graph_tokens == 0, "native: graph from the start")
    prompt = ids[:4]
    gg = greedy(eng, prompt, 40)
    check(gg == greedy(eng, prompt, 40, read_path="graph"), "native: story cold replay")
    check(all(np.isfinite(lp) for _, lp in gg), "native: finite generation scores")
    raises(lambda: eng.session(), "the default session needs max_tokens")
    raises(lambda: eng.session(read_path="graph"), "the graph path needs max_tokens")
    raises(lambda: eng.session(read_path="array"), "a budget cannot be bypassed with array")
    raises(lambda: eng.session(read_path="array", max_tokens=4), "the retired path is refused")
    raises(lambda: eng.story_session(4, read_path="array"), "no story array path")
    raises(lambda: eng.session(read_path="tree", max_tokens=4), "an unknown read path is refused")
    s = eng.session(read_path="graph", max_tokens=2)
    s.push(5)
    s.push_unscored(4)
    z = s.next_logits()[0]
    raises(lambda: s.push(3), "a full token graph refuses a token")
    check(s.tokens == [5, 4] and s.graph_tokens == 2 and np.array_equal(s.next_logits()[0], z),
          "the refusal changes nothing")


def historical():
    """On bc and fr: every logit, route, history entry, greedy choice and score against the frozen array build."""
    reference = references()
    for name in ("bc", "fr"):
        m = qlm.load(name, offline=True)
        eng = m.engine
        ids = [i for i in m.encode("the dog wanted to play with the cat , so the dog ran to the park .")]
        check_batch(eng, ids)
        expected_trace, expected_generation = reference[name]
        g = trace(eng, ids, read_path="graph", max_tokens=len(ids))
        rows, history = g
        actual = digest([[(row.hex(), route) for row, route in rows], history])
        check(actual == expected_trace, f"{name}: routes, logits and history match frozen array trace")
        check(g == trace(eng, ids, max_tokens=len(ids)), f"{name}: default cold replay")
        s = eng.session(max_tokens=len(ids))
        check(s.read_path == "graph" and s.graph_tokens == 0, f"{name}: graph from the start")
        prompt = m.encode("once upon a time")[:4]
        gg = greedy(eng, prompt, 200)
        print(name, "graph digests", actual, digest(gg))
        check(digest(gg) == expected_generation, f"{name}: 200 greedy tokens and scores match array reference")
        check(gg == greedy(eng, prompt, 200, read_path="graph"), f"{name}: story cold replay")


def main():
    general()
    historical()
    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--array-reference"]:
        print(json.dumps(array_digests()))
    else:
        main()
