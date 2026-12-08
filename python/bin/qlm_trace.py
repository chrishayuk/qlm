#!/usr/bin/env python3
"""A native Q-LM computation trace (the engine's `Trace` level), verified against the Python reference.

The golden example for the explainer series (FIND is not READ): one learned addressing
operation, (q, k) = (w, w), from WORKING-GRAPH-001, run under two value types:
- v = "w":    read the addressed node's word (WG-001's write)       -> reads "named";
- v = "succ": read the addressed node's successor (WG-002's value)  -> reads "lily".

The lift table is counted natively exactly as WG-001 counted it: TinyStories (the research
repo's `data/ts`), the first 10,000 training sentences, the first 300 stories of their first
90%. The engine's count is bit-identical to `v4/wgraph.py` (docs/PARITY.md). The input is
read as the model reads it: lowercase tokens, a sentence end (END) after ".".

Every pass at every position runs exactly as in scoring. The trace is the final position's
(the query "named"). Decoders recorded for each value type:
- identity (WG-002 R-id): the written feature predicts its own values;
- successor read-out (WG-001): what followed the addressed nodes.

Verification: the same input and lift table run through the Python reference (`wgraph`,
TIE = "node"). The addressed nodes and scores, the written feature and both decoders' full
distributions must agree. The worst difference is recorded in the output.

Output: deterministic JSON (sorted keys, no timestamps; data identified by SHA-256).

    QLM_RESEARCH=../esoteric/q-lm .venv/bin/python python/bin/qlm_trace.py [--text "..."] [--out trace.json]
"""
import collections, hashlib, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
RESEARCH = os.path.abspath(os.environ.get("QLM_RESEARCH", os.path.join(ENGINE, "..", "esoteric", "q-lm")))
sys.path.insert(0, os.path.join(RESEARCH, "v2"))
sys.path.insert(0, os.path.join(RESEARCH, "v4"))
import core, wgraph  # noqa: E402
import qlm  # noqa: E402

args = sys.argv[1:]
text = args[args.index("--text") + 1] if "--text" in args else "a girl named lily saw a cat . the girl named"
out = args[args.index("--out") + 1] if "--out" in args else os.path.join(ENGINE, "traces", "golden-find-not-read.json")
N, LIFT_STORIES, TOP = 10000, 300, 10
DATA = os.path.join(RESEARCH, "data/ts")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(path):
    r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + ("+uncommitted" if dirty else "")


core.setup(DATA, N)
hard, _, _ = core.learn(np.arange(core.V), 256, 1)
cls_list = [int(x) for x in hard]
cls = lambda w: cls_list[w] if w < len(cls_list) else -1
END, wid = core.END, core.wid
inv = {i: w for w, i in wid.items()}
inv[END] = "END"
uni = collections.Counter(w for s in core.enc for w in s + [END])
NT = sum(uni.values())
p_uni = [(uni[w] + 0.01) / (NT + 0.01 * (core.V + 1)) for w in range(core.V + 1)]
ids = [int(x) for x in open(os.path.join(DATA, "train.txt.story"))][:N]
cut = int(0.9 * len(core.enc))
lift_st = wgraph.stories_of(core.enc[:cut], ids[:cut])[:LIFT_STORIES]  # composite.py's WG sample

words = text.lower().split()
missing = [w for w in words if w not in wid]
if missing:
    raise SystemExit(f"not in the vocabulary: {missing}")
toks = []
for w in words:
    toks.append(wid[w])
    if w in (".", "!", "?"):
        toks.append(END)  # the model reads a sentence end after sentence-final punctuation

lift = qlm.learn.count_lift(lift_st, [], [], "w", "w", cls_list, END)
ref_lift = wgraph.count_lift(lift_st, [], [], "w", "w", cls, END)
assert list(lift.to_dict().items()) == list(ref_lift.items()), "lift table differs from the reference"
wgraph.TIE = "node"


def native(v, predict):
    g = qlm.graph.Graph([["w", "w", v]], [lift], cls_list, END, False, predict, p_uni)
    g.tracing = True
    for t, tok in enumerate(toks):
        if t >= 1:
            g.run()  # every pass at every position, as in scoring
        g.add(tok)
    g.take_trace()  # discard earlier positions' passes
    dist, rest = g.dist()  # the final position: runs the pass once more, traced
    return g, g.take_trace(), dist, rest


def reference(v, predict):
    g = wgraph.Graph([("w", "w", v)], [ref_lift], cls, False, predict)
    for t, tok in enumerate(toks):
        if t >= 1:
            g.run()
        g.add(tok, END)
    d = g.dist(lambda y: p_uni[y])
    return g, d


def full(dist, rest):
    return np.array([dist.get(y, rest * p_uni[y]) for y in range(core.V + 1)])


configs, worst = [], 0.0
for v, label in (("w", "read the addressed word (WG-001)"), ("succ", "read the successor (WG-002 value projection)")):
    rec = {"op": {"q": "w", "k": "w", "v": v}, "meaning": label, "decoders": {}}
    for predict, dname in (("id", "identity (WG-002 R-id): the written feature predicts its own values"),
                           ("final", "successor read-out (WG-001): what followed the addressed nodes")):
        g, tr, dist, rest = native(v, predict)
        rg, rd = reference(v, predict)
        (p,) = tr
        qn = p["node"]
        # reference: the same final-position pass, recomputed from the reference graph's state
        ref_addr = list(wgraph.Graph.address(rg, 1, "w", "w", ref_lift).items())
        ref_written = list(rg.nodes[qn]["f"].get("p1", {}).items())
        nd = full(dist, rest)
        rdv = np.array([rd.get(y, rd["__rest__"] * p_uni[y]) for y in range(core.V + 1)])
        diffs = {
            "matches": max([abs(a[1] - b[1]) for a, b in zip(p["matches"], ref_addr)] or [0.0]) if [a[0] for a in p["matches"]] == [b[0] for b in ref_addr] else float("inf"),
            "written": max([abs(a[1] - b[1]) for a, b in zip(p["written"], ref_written)] or [0.0]) if [a[0] for a in p["written"]] == [b[0] for b in ref_written] else float("inf"),
            "distribution": float(np.max(np.abs(nd - rdv) / rdv)),
        }
        worst = max(worst, *diffs.values())
        top = np.argsort(-nd, kind="stable")[:TOP]
        rec["decoders"][predict] = {"meaning": dname, "top": [{"token": inv[int(y)], "p": float(nd[y])} for y in top],
                                    "rest": float(rest), "reference_difference": diffs}
        if predict == "id":  # the operation's own trace is the same under both decoders; record it once
            rec["trace"] = {
                "query_node": qn, "query_token": inv[toks[qn]],
                "query_features": [{"value": inv.get(a, a), "weight": w} for a, w in p["query"]],
                "matches": [{"node": n, "token": inv[toks[n]], "score": s, "lift": lift.get(toks[qn], toks[n])} for n, s in p["matches"]],
                "total": p["total"], "strength": p["strength"],
                "read": [{"from_node": n, "from_token": inv[toks[n]], "value": inv[x], "weight": w} for n, x, w in p["read"]],
                "written": [{"value": inv[x], "weight": w} for x, w in p["written"]],
                "written_type": "p1",
                "revised_nodes": p["revised"],
            }
    configs.append(rec)

doc = {
    "engine": "qlm",
    "trace_level": "Trace",
    "qlm_version": qlm.__version__,
    "engine_revision": git(ENGINE),
    "research_revision": git(RESEARCH),
    "parity_contract": "docs/PARITY.md: graph bit-identical to q-lm v4/wgraph.py with TIE = node",
    "data": {"dir": "q-lm/data-ts", "training_sentences": N, "lift_stories": LIFT_STORIES, "lift_entries": len(lift),
             "sha256": {f: sha(os.path.join(DATA, f)) for f in ("train.txt", "train.txt.story", "vocab.txt")}},
    "input": {"text": text, "tokens": [{"node": i, "token": inv[t]} for i, t in enumerate(toks)]},
    "configs": configs,
    "verified_against_reference": {"reference": "q-lm v4/wgraph.py (TIE = node)", "worst_difference": worst, "passed": worst < 1e-12},
}
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(doc, f, indent=1, sort_keys=True)
    f.write("\n")
print(f"wrote {out}; verified against the reference: worst difference {worst:.1e}")
for c in configs:
    t = c["trace"]
    print(f"  v={c['op']['v']:<4} matches " + ", ".join(f"{m['token']}@{m['node']} ({m['score']:.3f})" for m in t["matches"][:4])
          + f" | reads " + ", ".join(f"{r['value']} ({r['weight']:.3f})" for r in t["read"][:4])
          + f" | identity top: {c['decoders']['id']['top'][0]['token']} ({c['decoders']['id']['top'][0]['p']:.3f})"
          + f" | successor read-out top: {c['decoders']['final']['top'][0]['token']} ({c['decoders']['final']['top'][0]['p']:.3f})")
sys.exit(0 if worst < 1e-12 else 1)
