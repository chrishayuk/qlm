"""Bounded Token graph reads through the bindings, on a small native model the Rust CLI fits for the test
(native_fixture.fitted): routes, replay, refusals and budgets; it needs no published checkpoint.

    python python/tests/test_token_graph.py
"""
import shutil
import sys
import tempfile

import numpy as np
import qlm
from native_fixture import fitted

FAILS = []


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
        eng = qlm.load(fitted(tmp)).engine
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ids = [(i * 5 + i // 4) % eng.v for i in range(31)]
    check(len(set(ids)) == eng.v, "native: every word of the model is used")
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


def main():
    general()
    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
