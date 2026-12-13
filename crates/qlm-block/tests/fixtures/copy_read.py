"""Independent reference for the gated copy read (qlm_block::copy_read), written from the frozen contract text
(delivery's ENGINE-CONTRACT.md revision 2, "One step") in numpy, not from the engine and not from delivery's code.
Small random model data; texts with no candidate, repeats, a spelled follower, only spelled followers, a prompt
followed by generated words (which are read from but never copied), and a gate that opens.
Every matrix product is an ordered sum (the engine's order). Floats are written as their bit patterns. Usage: python3 copy_read.py > copy_read.json"""
import json, math, numpy as np
r = np.random.default_rng(28)
V, S, K, A = 12, 5, 3, 4               # words (END last), state width, projection width, address width
END, UNK = V - 1, 2
mean = r.normal(size=S); Pj = r.normal(size=(S, K)); L = r.normal(size=(2 * K, A)) * .6
RATES = [.5, .9]; F = 4 + len(RATES)
FM = r.normal(size=F) * .2; FS = r.uniform(.5, 2, size=F); TH = r.normal(size=F + 1); TH[0] = 1.5
CLIP, DCLIP, FLOOR, EFLOOR, TINY, THRESH = 30., 10., 1e-4, -700., 1e-300, .5

def vm(v, M):  # v @ M as ordered sums, per output column in row order
    out = np.zeros(M.shape[1])
    for x, row in zip(v, M): out = out + x * row
    return out

def step(x, written, q, lq, e):
    """x: words so far; written[j]: word j was generated; q[j]: address rows; lq: evidence log-probabilities"""
    t = len(x) - 1
    k = [j for j in range(1, t) if x[j + 1] != UNK and not written[j + 1]]
    if not k: return None
    c = -((np.array([q[j] for j in k]) - q[t]) ** 2).sum(1); w = np.exp(c - c.max()); w /= w.sum(); d = {}
    for j, b in zip(k, w): d[x[j + 1]] = d.get(x[j + 1], 0.) + b
    f = np.array([c.max(), math.log(max(d.values())), -(np.exp(lq) * np.maximum(lq, EFLOOR)).sum(),
                  sum(b for j, b in zip(k, w) if x[j] == x[t] and x[j - 1] == x[t - 1]), *e])
    z = 0.
    for i in range(F): z += (f[i] - FM[i]) / FS[i] * TH[i + 1]
    g = 1 / (1 + math.exp(-min(CLIP, max(-CLIP, TH[0] + z))))
    return dict(places=k, weights=w.tolist(), copy=[[int(a), float(b)] for a, b in d.items()], features=f.tolist(), gate=g)

def mix(rd, lp):
    if rd is None or rd["gate"] <= THRESH: return lp
    p = (1 - rd["gate"]) * np.exp(lp)
    for a, b in rd["copy"]: p[a] += rd["gate"] * b
    return np.log(p + TINY)

cases = []
def case(name, text, wide=2):
    """text: [(word, written)]; one step after every word: read, mix, then the next word settles the evidence"""
    x, wr, z, q, e, steps = [], [], [], [], [0.] * len(RATES), []
    pending = None
    for word, written in text:
        if pending is not None:
            rd, lq = pending
            if rd is not None:
                dl = max(-DCLIP, min(DCLIP, math.log(dict(map(tuple, rd["copy"])).get(word, 0.) + FLOOR) - lq[word])); e = [a * b + dl for a, b in zip(RATES, e)]
        x.append(word); wr.append(written); h = r.normal(size=S); zj = vm(h - mean, Pj); q.append(vm(np.r_[zj, z[-1]], L).tolist() if z else []); z.append(zj)
        lq = r.normal(size=V) * 2; lq[4] = -900.; lq -= np.logaddexp.reduce(lq)
        lp = np.r_[r.normal(size=V + wide)]; lp -= np.logaddexp.reduce(lp)
        rd = step(x, wr, q, lq, e); pending = (rd, lq)
        steps.append(dict(state=h.tolist(), projection=zj.tolist(), address=q[-1], evidence=lq.tolist(), row=lp.tolist(), running=list(e),
                          reading=rd, out=np.asarray(mix(rd, lp)).tolist()))
    cases.append(dict(name=name, words=[[int(a), "statistical" if b else "observed"] for a, b in text], steps=steps))
case("one word", [(4, 0)])
case("two words", [(4, 0), (5, 0)])
case("three words", [(4, 0), (5, 0), (6, 0)])
case("the same word", [(7, 0)] * 6)
case("a pattern", [(3, 0), (4, 0), (5, 0), (3, 0), (4, 0), (5, 0), (3, 0), (4, 0)])
case("a spelled follower", [(3, 0), (UNK, 0), (5, 0), (END, 0), (3, 0), (UNK, 0), (5, 0), (END, 0), (3, 0)])
case("only spelled followers", [(3, 0), (UNK, 0), (UNK, 0), (UNK, 0)])
case("a prompt then generated words", [(3, 0), (4, 0), (5, 0), (3, 0), (4, 0), (5, 1), (3, 1), (4, 1), (UNK, 1), (3, 1)])
case("everything generated", [(3, 1), (4, 1), (5, 1), (3, 1), (4, 1)])
acts = sum(s["reading"] is not None and s["reading"]["gate"] > THRESH for c in cases for s in c["steps"]); quiet = sum(s["reading"] is not None and s["reading"]["gate"] <= THRESH for c in cases for s in c["steps"])
def bits(o):
    """every float as its IEEE-754 bit pattern (an integer), so that reading the file loses nothing"""
    if isinstance(o, float): return int(np.float64(o).view(np.uint64))
    if isinstance(o, dict): return {k: bits(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [bits(v) for v in o]
    return o
print(json.dumps(bits(dict(V=V, S=S, K=K, A=A, end=END, unknown=UNK, mean=mean.tolist(), projection=Pj.ravel().tolist(), address=L.ravel().tolist(), rates=RATES,
                      feature_mean=FM.tolist(), feature_scale=FS.tolist(), gate=TH.tolist(), logit_clip=CLIP, delta_clip=DCLIP, copy_floor=FLOOR,
                      entropy_floor=EFLOOR, tiny=TINY, threshold=THRESH, acts=int(acts), quiet=int(quiet), cases=cases))))
