"""Engine against the Python reference on real TinyStories (research repo data, 10,000 sentences).

Writes bench/results/<timestamp>.json with the machine's load average, core count and both
repos' commits, so runs on a loaded machine are labelled as such.

    .venv/bin/python python/bench/bench_engine.py [--stories 100]
"""
import collections, datetime, json, os, platform, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.environ.get("QLM_RESEARCH", os.path.join(HERE, "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(RESEARCH, "v2"))
sys.path.insert(0, os.path.join(RESEARCH, "v4"))
import core, wgraph  # noqa: E402
import qlm  # noqa: E402

wgraph.TIE = "node"
n_st = int(sys.argv[sys.argv.index("--stories") + 1]) if "--stories" in sys.argv else 100
DATA, N = os.path.join(RESEARCH, "data/ts"), 10000
core.setup(DATA, N)
hard, _, _ = core.learn(np.arange(core.V), 256, 1)
cls_list = [int(x) for x in hard]
cls = lambda w: cls_list[w] if w < len(cls_list) else -1
END = core.END
uni = collections.Counter(w for s in core.enc for w in s + [END])
NT = sum(uni.values())
p_uni_list = [(uni[w] + 0.01) / (NT + 0.01 * (core.V + 1)) for w in range(core.V + 1)]
ids = [int(x) for x in open(os.path.join(DATA, "train.txt.story"))][:N]
stories = wgraph.stories_of(core.enc, ids)
lift_st, test_st = stories[:300], stories[300:300 + n_st]
flat = [[t for s in st for t in s + [END]] for st in test_st]
ntok = sum(map(len, flat))
ltok = sum(len(s) + 1 for st in lift_st for s in st)


def git(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def timed(f):
    t0 = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t0


res = []


def record(name, secs, tokens, **kw):
    r = dict(name=name, seconds=round(secs, 4), tokens=tokens, tokens_per_sec=round(tokens / secs), **kw)
    res.append(r)
    print(f"  {name:<58} {secs:8.3f}s  {r['tokens_per_sec']:>10,} tok/s" + "".join(f"  {k}={v}" for k, v in kw.items()))


print(f"lift counting on {len(lift_st)} stories ({ltok} tokens)")
ref1, t = timed(lambda: wgraph.count_lift(lift_st, [], [], "w", "w", cls, END)); record("count_lift (w,w): reference", t, ltok)
rs1, t2 = timed(lambda: qlm.learn.count_lift(lift_st, [], [], "w", "w", cls_list, END)); record("count_lift (w,w): engine sequential", t2, ltok, speedup=round(t / t2, 1))
_, t3 = timed(lambda: qlm.learn.count_lift(lift_st, [], [], "w", "w", cls_list, END, parallel=True)); record("count_lift (w,w): engine parallel", t3, ltok, speedup=round(t / t3, 1))
ref2, t = timed(lambda: wgraph.count_lift(lift_st, [("w", "w", "succ")], [ref1], "p1", "p1b", cls, END)); record("count_lift (p1,p1b) after 1 pass: reference", t, ltok)
rs2, t2 = timed(lambda: qlm.learn.count_lift(lift_st, [["w", "w", "succ"]], [rs1], "p1", "p1b", cls_list, END)); record("count_lift (p1,p1b): engine sequential", t2, ltok, speedup=round(t / t2, 1))
_, t3 = timed(lambda: qlm.learn.count_lift(lift_st, [["w", "w", "succ"]], [rs1], "p1", "p1b", cls_list, END, parallel=True)); record("count_lift (p1,p1b): engine parallel", t3, ltok, speedup=round(t / t3, 1))

print(f"story scoring on {len(flat)} stories ({ntok} tokens)")
for name, ops, pl, rl, frozen, pred in [
    ("1 pass (w,w,succ), final", [("w", "w", "succ")], [ref1], [rs1], False, "final"),
    ("2 passes with revision", [("w", "w", "succ"), ("p1", "p1b")], [ref1, ref2], [rs1, rs2], False, "final"),
    ("2 passes, frozen", [("w", "w", "succ"), ("p1", "p1b")], [ref1, ref2], [rs1, rs2], True, "final"),
]:
    def ref_run():
        for toks in flat:
            g = wgraph.Graph(ops, pl, cls, frozen, pred)
            for tok in toks:
                if g.nodes:
                    g.dist(lambda w: p_uni_list[w])
                g.add(tok, END)
    _, t = timed(ref_run); record(f"{name}: reference", t, ntok)
    prog = qlm.graph.Program([list(o) for o in ops], rl, cls_list, END, frozen, pred, p_uni_list)
    _, t2 = timed(lambda: [prog.graph().story_probs(f) for f in flat])
    record(f"{name}: engine sequential", t2, ntok, speedup=round(t / t2, 1))
    _, t3 = timed(lambda: prog.story_probs(flat)); record(f"{name}: engine parallel", t3, ntok, speedup=round(t / t3, 1))

meta = dict(
    time=datetime.datetime.now().isoformat(timespec="seconds"),
    machine=platform.machine(), system=platform.system(), python=platform.python_version(),
    cores=os.cpu_count(), load_average=list(os.getloadavg()),
    engine_commit=git(os.path.join(HERE, "..", "..")), research_commit=git(RESEARCH), qlm_version=qlm.__version__,
    data=f"q-lm/data-ts n={N}", lift_stories=len(lift_st), test_stories=len(flat),  # no machine-specific paths
)
os.makedirs(os.path.join(HERE, "..", "..", "bench", "results"), exist_ok=True)
out = os.path.join(HERE, "..", "..", "bench", "results", meta["time"].replace(":", "") + ".json")
json.dump(dict(meta=meta, results=res), open(out, "w"), indent=1)
print(f"load average {meta['load_average']} on {meta['cores']} cores; written {os.path.relpath(out)}")
