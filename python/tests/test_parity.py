"""Parity of the Rust engine (qlm) with the Python reference (q-lm/v4/wgraph.py, TIE = "node").

Uses the research repo's TinyStories data at 10,000 sentences. Set QLM_RESEARCH to the
q-lm research checkout (default: ../esoteric/q-lm next to this repo).

    .venv/bin/python python/tests/test_parity.py
"""
import collections, os, sys, time

import numpy as np

RESEARCH = os.environ.get("QLM_RESEARCH", os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(RESEARCH, "v2"))
sys.path.insert(0, os.path.join(RESEARCH, "v4"))
import core, wgraph  # noqa: E402
import qlm  # noqa: E402

wgraph.TIE = "node"
DATA, N = os.path.join(RESEARCH, "data-ts"), 10000
core.setup(DATA, N)
hard, _, _ = core.learn(np.arange(core.V), 256, 1)
cls_list = [int(x) for x in hard]
cls = lambda w: cls_list[w] if w < len(cls_list) else -1
END = core.END
uni = collections.Counter(w for s in core.enc for w in s + [END])
NT = sum(uni.values())
p_uni_list = [(uni[w] + 0.01) / (NT + 0.01 * (core.V + 1)) for w in range(core.V + 1)]
p_uni = lambda w: p_uni_list[w]
ids = [int(x) for x in open(os.path.join(DATA, "train.txt.story"))][:N]
stories = wgraph.stories_of(core.enc, ids)
lift_st, test_st = stories[:40], stories[300:330]

fails = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


def same_lifts(a, b):
    return list(a.items()) == list(b.items())


print("lift counting")
t0 = time.time(); py1 = wgraph.count_lift(lift_st, [], [], "w", "w", cls, END); tp = time.time() - t0
t0 = time.time(); rs1 = qlm.count_lift(lift_st, [], [], "w", "w", cls_list, END); tr = time.time() - t0
check("(w, w) after nothing: identical keys, order and values", same_lifts(py1, rs1.to_dict()), f"({len(py1)} lifts; python {tp:.2f}s, rust {tr:.3f}s, {tp / max(tr, 1e-9):.0f}x)")
ops1 = [("w", "w", "succ")]
py2 = wgraph.count_lift(lift_st, ops1, [py1], "p1", "p1b", cls, END)
rs2 = qlm.count_lift(lift_st, [list(o) for o in ops1], [rs1], "p1", "p1b", cls_list, END)
check("(p1, p1b) after (w, w, succ): identical", same_lifts(py2, rs2.to_dict()), f"({len(py2)} lifts)")
py3 = wgraph.count_lift(lift_st, [("w", "w", "succ"), ("p1", "p1b")], [py1, py2], "p2", "w", cls, END)
rs3 = qlm.count_lift(lift_st, [["w", "w", "succ"], ["p1", "p1b"]], [rs1, rs2], "p2", "w", cls_list, END)
check("(p2, w) after two passes: identical", same_lifts(py3, rs3.to_dict()), f"({len(py3)} lifts)")

configs = [
    ("1 pass, successor values, final", [("w", "w", "succ")], [py1], [rs1], False, "final"),
    ("1 pass, word values, identity", [("w", "w")], [py1], [rs1], False, "id"),
    ("2 passes, revision, final", [("w", "w", "succ"), ("p1", "p1b")], [py1, py2], [rs1, rs2], False, "final"),
    ("2 passes, accumulated", [("w", "w", "succ"), ("p1", "p1b")], [py1, py2], [rs1, rs2], False, "all"),
    ("2 passes, frozen", [("w", "w", "succ"), ("p1", "p1b")], [py1, py2], [rs1, rs2], True, "final"),
    ("3 passes", [("w", "w", "succ"), ("p1", "p1b"), ("p2", "w")], [py1, py2, py3], [rs1, rs2, rs3], False, "final"),
]
print("class reads and a 4-node budget (BLOCK-001 S2-joint), frozen, 30 held-out stories")
for v in ("c", "w"):
    worst, feat_ok = 0.0, True
    for story in test_st:
        toks = [t for s in story for t in s + [END]]
        gp = wgraph.Graph([("w", "w", v)], [py1], cls, True, "final", max_addr=4)
        gr = qlm.Program([["w", "w", v]], [rs1], cls_list, END, True, "final", p_uni_list, max_addr=4).graph()
        for tok in toks:
            if gp.nodes:
                gp.run(); gr.run()
            gp.add(tok, END); gr.add(tok)
        for i, nd in enumerate(gp.nodes):
            if list(nd["f"].get("p1", {}).items()) != list(gr.features(i, "p1").items()):
                feat_ok = False
    check(f"value {v}, max_addr 4: every node's written reads identical", feat_ok)

print("graph state and probabilities, 30 held-out stories")
for name, ops, pl, rl, frozen, predict in configs:
    worst, n, tp, tr, feat_ok = 0.0, 0, 0.0, 0.0, True
    for story in test_st:
        toks = [t for s in story for t in s + [END]]
        t0 = time.time()
        gp = wgraph.Graph(ops, pl, cls, frozen, predict)
        ref = []
        for tok in toks:
            d = gp.dist(p_uni) if gp.nodes else {"__rest__": 1.0}
            ref.append(max(d.get(tok, d["__rest__"] * p_uni(tok)), 1e-12))
            gp.add(tok, END)
        tp += time.time() - t0
        t0 = time.time()
        gr = qlm.Graph([list(o) for o in ops], rl, cls_list, END, frozen, predict, p_uni_list)
        got = gr.story_probs(toks)
        tr += time.time() - t0
        worst = max(worst, max(abs(a - b) / b for a, b in zip(got, ref)))
        n += len(toks)
        types = sorted({t for nd in gp.nodes for t in nd["f"]})
        for i, nd in enumerate(gp.nodes):
            for t in types:
                a, b = list(nd["f"].get(t, {}).items()), list(gr.features(i, t).items())
                if a != b or abs(nd["disc"].get(t, 0.0) - gr.discarded(i, t)) > 0:
                    feat_ok = False
    check(f"{name}: probabilities", worst == 0.0, f"(worst relative difference {worst:.1e} over {n} tokens; python {tp:.2f}s, rust {tr:.3f}s, {tp / max(tr, 1e-9):.0f}x)")
    check(f"{name}: every node's features and discarded mass identical", feat_ok)

print("parallel paths, all cores")
t0 = time.time(); par = qlm.count_lift(stories[:300], [], [], "w", "w", cls_list, END, parallel=True); tpar = time.time() - t0
t0 = time.time(); seq = qlm.count_lift(stories[:300], [], [], "w", "w", cls_list, END); tseq = time.time() - t0
t0 = time.time(); ref = wgraph.count_lift(stories[:300], [], [], "w", "w", cls, END); tref = time.time() - t0
sd, pd = seq.to_dict(), par.to_dict()
check("sequential lift counting on 300 stories identical to the reference", same_lifts(ref, sd), f"(python {tref:.1f}s, rust {tseq:.2f}s, {tref / tseq:.0f}x)")
rel = max(abs(pd[x] - sd[x]) / sd[x] for x in sd) if list(pd) == list(sd) else float("inf")
check("parallel lift counting: same keys and order, values within 1e-12", rel < 1e-12, f"(worst relative difference {rel:.1e}; rust parallel {tpar:.2f}s, {tref / tpar:.0f}x)")
prog = qlm.Program([["w", "w", "succ"], ["p1", "p1b"]], [rs1, rs2], cls_list, END)
flat = [[t for s in st for t in s + [END]] for st in stories[300:600]]
t0 = time.time(); many = prog.story_probs(flat, p_uni_list); tm = time.time() - t0
t0 = time.time(); one = [qlm.Graph([["w", "w", "succ"], ["p1", "p1b"]], [rs1, rs2], cls_list, END, False, "final", p_uni_list).story_probs(f) for f in flat]; to = time.time() - t0
check("parallel story scoring identical to sequential", many == one, f"(300 stories, {sum(map(len, flat))} tokens: sequential {to:.2f}s, parallel {tm:.2f}s, {to / tm:.1f}x)")

print("FAILED: " + ", ".join(fails) if fails else "PARITY OK: identical to the reference")
sys.exit(1 if fails else 0)
