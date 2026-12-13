"""Independent reference for the provenance-weighted evidence read (qlm_block::evidence_read), written from the
frozen contract text (MEMORY-CONTRACT.md revision 2, sections 2 to 5) in numpy, not from the engine and not from
the research code. Small random model data; histories that cross the window, repeat words, start sentences, mix
origins and include the cleared word. Usage: python3 evidence_read.py > evidence_read.json"""
import json, numpy as np
r = np.random.default_rng(30)
V, D, S, B, W = 14, 4, 9, 6, 7          # words (END last), vector width, state width, buckets, window
END, UNK = V - 1, 2
E = r.normal(size=(V, D)); E /= np.linalg.norm(E, axis=1, keepdims=True)
P = dict(bias=r.normal(size=V) * .1, rec=r.normal(size=B), recw=r.normal(size=(B, D)), wfree=r.normal(size=V), cnt=r.normal(size=B),
         gate=r.normal(size=(S, B)), sw=r.normal(size=(S, D)), ctx=r.normal(size=(D, D)), m1=r.normal(size=B), m2=r.normal(size=B),
         m1w=r.normal(size=D), top=r.normal(size=(3 * D, D)), sst=r.uniform(.5, 2, size=S), tsd=r.uniform(.5, 2, size=3 * D))
scale = .17
T = {k: r.normal(size=B) * .3 for k in ("tc", "dcnt", "tm1", "tm2", "tx")}
EDGES, FADES = [0, 1, 2, 4, 8], [.8, .95, .99]
# the state: x (3 columns), then two projected groups (base columns [0, 2]; read "story" of width 4), scaled
XW = 3; G1, G2 = [0, 2], 4
proj = [dict(mean=r.normal(size=2), P=r.normal(size=(2, 2))), dict(mean=r.normal(size=4), P=r.normal(size=(4, 4)))]
zscale = r.uniform(.5, 2, size=6)

def state(x, base, story):
    f = lambda v: np.asarray(v, np.float32).astype(float)
    z = np.concatenate([(f(np.asarray(base)[G1]) - proj[0]["mean"]) @ proj[0]["P"], (f(story) - proj[1]["mean"]) @ proj[1]["P"]])
    return np.concatenate([f(x), z * zscale])

def evidence(hist, st_):
    """hist: [(word, written)] oldest first"""
    v = P["bias"].copy(); n = len(hist)
    if not n: return v
    st = st_ / P["sst"]; y = [w for w, _ in hist]; wr = [float(o) for _, o in hist]
    sn, rc, k, seen = [], [], 0, {}
    for w in y:
        seen[w] = seen.get(w, 0) + 1; sn.append(k); rc.append(seen[w]); k += w == END
    lo = max(0, n - W); bk = lambda h: int(np.searchsorted(EDGES, k - sn[h]))
    latest = {}
    for h in range(lo, n): latest[y[h]] = h
    for w, h in sorted(latest.items(), key=lambda t: t[1]):
        if w == END: continue
        b = bk(h)
        q = P["rec"][b] + (P["recw"][b] * E[w]).sum() + P["wfree"][w] + P["cnt"][b] * np.log(rc[h]) + (st @ P["gate"])[b] + E[w] @ (st @ P["sw"])
        v[w] += q * (1 + wr[h] * T["tc"][b]) + wr[h] * T["dcnt"][b] * np.log(rc[h])
    now1 = y[-1]
    for h in range(max(lo, 1), n):
        if y[h] == END: continue
        b, pre = bk(h), y[h - 1]
        M1 = (pre == now1) * (P["m1"][b] + E[now1] @ P["m1w"])
        M2 = (pre == now1 and h >= 2 and n >= 2 and y[h - 2] == y[-2]) * P["m2"][b]
        CX = E[pre] @ (E[now1] @ P["ctx"])
        v[y[h]] += (1 + wr[h] * T["tm1"][b]) * M1 + (1 + wr[h] * T["tm2"][b]) * M2 + (1 + wr[h] * T["tx"][b]) * CX
    e = E[y[::-1][:W]]; t = []
    for d in FADES:
        kk = d ** np.arange(len(e)); t.append((kk @ e) / max(kk.sum(), 1.))
    return v + E @ ((np.concatenate(t) / P["tsd"]) @ P["top"])

def mix(lp, ev):
    ev = ev.copy(); ev[UNK] = 0.; q = np.maximum(lp, -700.) * (1 + scale); q[:V] += ev; return q - np.logaddexp.reduce(q)

cases = []
def case(name, hist):
    x, base, story = r.normal(size=XW), r.normal(size=4), r.normal(size=4)
    lp = r.normal(size=V + 3) * 2; lp[5] = -900.; lp -= np.logaddexp.reduce(lp)
    s = state(x, base, story); ev = evidence(hist, s)
    cases.append(dict(name=name, history=[[int(w), "statistical" if o else "observed"] for w, o in hist], x=x.tolist(), base=base.tolist(),
                      story=story.tolist(), lp=lp.tolist(), state=s.tolist(), evidence=ev.tolist(), out=mix(lp, ev).tolist()))
case("empty", [])
case("one word", [(4, 0)])
case("two words", [(4, 0), (4, 1)])
case("repeat inside a sentence", [(4, 0), (5, 0), (4, 0), (6, 1), (4, 1)])
case("across sentence ends", [(4, 0), (5, 0), (END, 0), (4, 0), (5, 1), (END, 1), (4, 1), (5, 1), (4, 1)])
case("after an end", [(4, 0), (5, 0), (END, 0), (6, 1), (END, 1)])
long = [(int(w), int(i >= 6)) for i, w in enumerate(r.integers(3, V, size=40))]
long[10] = long[20] = long[30] = (END, 1); long[33] = (UNK, 1); long[36] = (UNK, 1)
case("past the window, many sentences, cleared word", long)
case("two-word match", [(7, 0), (8, 0), (9, 0), (END, 0), (7, 1), (8, 1), (3, 1), (7, 1), (8, 1)])
print(json.dumps(dict(V=V, D=D, S=S, window=W, end=END, cleared=[UNK], edges=EDGES, fades=FADES, scale=scale, floor=-700.,
                      E=E.ravel().tolist(), **{k: np.asarray(a).ravel().tolist() for k, a in P.items()}, trust={k: a.tolist() for k, a in T.items()},
                      x_width=XW, groups=[dict(base=G1, mean=proj[0]["mean"].tolist(), P=proj[0]["P"].ravel().tolist()),
                                          dict(read="story", mean=proj[1]["mean"].tolist(), P=proj[1]["P"].ravel().tolist())],
                      zscale=zscale.tolist(), cases=cases)))
