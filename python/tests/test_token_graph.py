"""Token prediction over the working graph, from Python: the read-path switch of `BlockModel.session` and
`BlockModel.story_session`. On the published checkpoints (bc, fr; cached in $QLM_HOME, opened offline) the graph
path's routes, logits and greedy generation equal the array path's exactly; the switch's arguments are explicit
and checked; a full token graph refuses a token and changes nothing.

    QLM_HOME=~/.cache/qlm QLM_OFFLINE=1 python python/tests/test_token_graph.py
"""
import sys

import numpy as np
import qlm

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


def main():
    for name in ("bc", "fr"):
        m = qlm.load(name, offline=True)
        eng = m.engine
        ids = [i for i in m.encode("the dog wanted to play with the cat , so the dog ran to the park .")]
        a = trace(eng, ids)
        g = trace(eng, ids, read_path="graph", max_tokens=len(ids))
        check(a == g, f"{name}: routes, logits and history equal on both read paths ({len(ids)} positions)")
        s = eng.session(read_path="graph", max_tokens=len(ids))
        check(s.read_path == "graph" and eng.session().read_path == "array", f"{name}: the read path is reported")
        prompt = m.encode("once upon a time")[:4]
        ga = greedy(eng, prompt, 200, read_path="array")
        gg = greedy(eng, prompt, 200)
        check(ga == gg, f"{name}: 200 greedy tokens identical on both paths (the story default is the graph)")
    raises(lambda: eng.session(read_path="graph"), "the graph path needs max_tokens")
    raises(lambda: eng.session(max_tokens=4), "max_tokens is only for the graph path")
    raises(lambda: eng.session(read_path="tree", max_tokens=4), "an unknown read path is refused")
    s = eng.session(read_path="graph", max_tokens=2)
    s.push(5)
    s.push_unscored(6)
    z = s.next_logits()[0]
    raises(lambda: s.push(7), "a full token graph refuses a token")
    check(s.tokens == [5, 6] and s.graph_tokens == 2 and np.array_equal(s.next_logits()[0], z),
          "the refusal changes nothing")
    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
