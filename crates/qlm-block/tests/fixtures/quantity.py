"""Generates quantity.json: reference runs of the computation primitives (qlm_block::quantity,
counted_gate, compare) from the unchanged research code q-lm-arch v6/numop.py, v6/numread.py and
v6/boolread.py, on synthetic texts and a stand-in backend with a fixed seed.

1. parse: numop.parse over synthetic texts (numerals, groups, decimals, $, %, percent, number words,
   "half" in and out of the question, no question, empty): tokens (numop.TOK), sentences, question,
   records.
2. frame: numread.frame over synthetic word sequences.
3. derive: numop.Doc.dist with the frozen selector (runs/explore/arch045x-arch045-numC.npz, beam 20,
   depth 2, and beam 3 / depth 3): every candidate in the reference's order, labelled by its structure
   (an enumeration replicated here and checked against numop's own values and features), its score,
   and the reference's P(value) (keys round(v, 6)). The Rust test scores by looking the label up.
4. gate: NumReadBackend.lam on synthetic counts (s = 2, coarse key = first two components); keys as
   word lists (w-2, w-1, question-type words; no question type as two None).
5. status: boolread.status over a synthetic embedding, content mask and entity state.
6. session: numread._NS.next_log_probs / push_unscored, unchanged, over a stand-in backend
   (lp a formula of the position over the extended vocabulary), with scripted reads (gate λ, P(value))
   and scripted comparison statuses for the answer read (table: be.bool["tab"]).

    QLM_ARCH=<q-lm-arch checkout> python3 quantity.py > quantity.json
"""
import itertools, json, math, os, sys

import numpy as np

A = os.environ["QLM_ARCH"]
sys.path.insert(0, os.path.join(A, "v6"))
os.chdir(A)
import numop  # noqa: E402
import numread as NR  # noqa: E402
import boolread as BR  # noqa: E402
import openvocab as O  # noqa: E402

out = {"source": "q-lm-arch v6/numop.py, numread.py, boolread.py (unchanged) on synthetic data; seed 20261207"}
rng = np.random.default_rng(20261207)

# 1. parse --------------------------------------------------------------------------------------
TEXTS = [
    "tom has 3 apples . he buys 12 more . how many apples does tom have ?",
    "a shirt costs $1,250.50 and a hat costs $7 . what is the total ?",
    "sam ate half of the 24 cakes . then twelve friends came ! how many cakes are left ?",
    "how many is half of 10 ?",
    "the price rose by 20 % and then by 5 percent . what is twice the price ?",
    "there were 007 cats and 2.50 dogs",
    "",
    "no numbers here . none at all ?",
    "a dozen eggs and a hundred pens . each pen costs 3 . what do they cost ?",
    "double the 4 boxes . is it triple ? 9 and 0.125 and 1,000,000",
]
out["parse"] = []
for t in TEXTS:
    recs, sents, qi = numop.parse(t)
    out["parse"].append({"text": t, "tokens": numop.TOK.findall(t.lower()), "sentences": [len(s) for s in sents], "question": qi,
                         "records": [[r["v"], r["s"], r["j"], r["word"]] for r in recs]})
out["numeral_words"] = {w: v for w, v in numop.NUMERAL.items()}

# 2. frame --------------------------------------------------------------------------------------
FRAMES = [
    "q : what is 3 plus 4 ? \n a :",
    "question : tom has 3 . how many ? \n answer : 7 \n question : sam has 2 . he gets 5 more . how many ?",
    "tom has 3 apples and 4 pears",
    "question : a ? b ? \n answer",
    "q :",
    ": q : x",
] + [" ".join(["w"] * 230 + ["?", "x"])]
out["frame"] = []
for f in FRAMES:
    w = f.split(" ")
    out["frame"].append({"words": w, "frame": NR.frame(w)})

# 3. derive -------------------------------------------------------------------------------------
theta, W = numop.load_model("runs/explore/arch045x-arch045-numC.npz")
DERIVE = [
    "noah has 36 buttons . ivy has 8 buttons . kate keeps 3 pencils at home . by how many buttons does noah lead ivy ?",
    "finn had 19 buttons . finn got 7 more . then finn lost 17 . how many buttons does finn have now ?",
    "compute 91 times 17 ?",
    "a box holds 12 eggs . there are 5 boxes and 3 eggs broke . how many eggs are left ?",
    "lucy has 10 coins . she gives 4 to tom and 0 to sam . how many coins does she have ?",
    "what is 7 divided by 2 ?",
    "tom has 3 apples .",
]


def label_items(doc, beam, depth):
    """The reference's candidates in order, with structural labels, replicating Doc.candidates/extend's loops."""
    R = doc.recs
    labs = [f"r{i}" for i in range(len(R))]
    vals = [r["v"] for r in R]
    d1 = []
    for i, k in itertools.permutations(range(len(R)), 2):
        for op in numop.OPS:
            v = numop.apply(op, R[i]["v"], R[k]["v"])
            if v is None:
                continue
            d1.append((f"({op} r{i} r{k})", v, {i, k}))
    c0, ref_d1 = doc.candidates()
    assert [v for v, _, _, _, _ in ref_d1] == [v for _, v, _ in d1]
    labs += [l for l, _, _ in d1]
    vals += [v for _, v, _ in d1]
    prev, prev_ref = d1, ref_d1
    for level in range(2, depth + 1):
        if not prev_ref:
            break
        sc = np.array([doc.score(theta, W, f, dk) for _, f, dk, _, _ in prev_ref])
        nxt = []
        for ix in np.argsort(-sc, kind="stable")[:beam]:
            l1, v1, used = prev[ix]
            for k, c in enumerate(R):
                if k in used:
                    continue
                for op in numop.OPS:
                    for first in (True, False):
                        v = numop.apply(op, v1, c["v"]) if first else numop.apply(op, c["v"], v1)
                        if v is None or not math.isfinite(v) or abs(v) > 1e9:
                            continue
                        nxt.append((f"({op} {l1} r{k})" if first else f"({op} r{k} {l1})", v, used | {k}))
        prev_ref = doc.extend(prev_ref, theta, W, beam, level)
        assert [v for v, _, _, _, _ in prev_ref] == [v for _, v, _ in nxt]
        labs += [l for l, _, _ in nxt]
        vals += [v for _, v, _ in nxt]
        prev = nxt
    return labs, vals


out["derive"] = []
for beam, depth in ((20, 2), (3, 3)):
    for t in DERIVE:
        d = numop.Doc(t)
        dist, cands, p = d.dist(theta, W, beam, depth)
        labs, vals = label_items(d, beam, depth)
        assert len(labs) == len(cands) and all(v == c[0] for v, c in zip(vals, cands))
        scores = [float(d.score(theta, W, f, dk)) for _, f, dk in cands]
        out["derive"].append({"text": t, "beam": beam, "depth": depth, "tokens": numop.TOK.findall(t.lower()),
                              "items": [[l, float(v), s] for l, v, s in zip(labs, vals, scores)],
                              "dist": [[k, float(v)] for k, v in dist.items()]})


def _fmt_dist(dist):
    o = {}
    for v, q in dist.items():
        s = NR.fmt(v)
        if s is not None:
            o[s] = o.get(s, 0.0) + q
    z = sum(o.values())
    return {s: q / z for s, q in o.items()} if z > 0 else {}


for e in out["derive"]:
    e["said"] = [[s, float(q)] for s, q in _fmt_dist({k: v for k, v in e["dist"]}).items()]

# 4. gate ---------------------------------------------------------------------------------------
words = ["answer", ":", "is", "the", "?", None]
qts = [("how", "many"), ("what", "is"), ("why",), (), None]
n, hit = {}, {}
for _ in range(60):
    k = (words[rng.integers(0, 6)], words[rng.integers(0, 6)], qts[rng.integers(0, 5)])
    n[k] = n.get(k, 0) + int(rng.integers(1, 50))
    hit[k] = min(n[k], hit.get(k, 0) + int(rng.integers(0, 30)))
be = NR.NumReadBackend.__new__(NR.NumReadBackend)
be.fixed_lam, be.lam_a, be.lam_b = None, 0.1, 20.0
import collections  # noqa: E402
nc, hc = collections.Counter(), collections.Counter()
for k, v in n.items():
    nc[k[:2]] += v; hc[k[:2]] += hit.get(k, 0)
be.stats = {"n": n, "hit": hit, "nc": nc, "hc": hc}
queries = list(n)[:20] + [(words[rng.integers(0, 6)], words[rng.integers(0, 6)], qts[rng.integers(0, 5)]) for _ in range(20)] + [("zz", "yy", None)]


def words4(k):  # the caller's key: (w-2, w-1) and the question-type words; None (no question) as two empty words
    return [k[0], k[1]] + ([None, None] if k[2] is None else list(k[2]))


out["gate"] = {"a": 0.1, "b": 20.0, "s": 2.0, "width": 4, "vocab": ["the", "answer", "is"],
               "counts": [[words4(k), n[k], hit.get(k, 0)] for k in n],
               "queries": [[words4(k), be.lam(k)] for k in queries]}

# 5. status -------------------------------------------------------------------------------------
NV, D = 40, 8
X = rng.normal(size=(NV, D))
X[5] = X[6] + 0.3 * rng.normal(size=D)  # two words of one kind
X[7] = X[6] + 0.2 * rng.normal(size=D)
Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
BR._X = Xn
content = np.ones(NV, bool); content[[0, 1, 2]] = False


class SS:
    pass


ss = SS(); ss.be = SS(); ss.be.content = content
ss.state = {10: {1: (5, 1), 2: (20, 2)}, 11: {1: (7, 3)}, 12: {}}
QS = [[10, 5], [10, 6], [10, 7, 6], [3, 11, 7], [11, 5], [12, 5], [1, 2, 3], [10, 0, 20], [10, 39, 30], [3, 4]]
out["status"] = {"emb": X.tolist(), "content": content.tolist(), "tau": 0.4,
                 "state": {str(e): [[v, t] for v, t in s.values()] for e, s in ss.state.items()},
                 "cases": [[q, BR.status(ss, q)] for q in QS]}

# 6. session ------------------------------------------------------------------------------------
BASE = ["<unk>", "<end>", "-", "yes", "no", "answer", ":", "the", "is", "a", "0", "1", "2", "3", "5", "12", "7", "?"]
V = len(BASE)
idx = {w: i for i, w in enumerate(BASE)}
NVX = V + 2 + len(O.SYMS)


def lp_at(pos):
    raw = 2.0 * np.sin(0.53 * np.arange(NVX) + 0.21 * pos) + 0.3 * np.cos(1.7 * np.arange(NVX))
    return raw - (raw.max() + np.log(np.exp(raw - raw.max()).sum()))


class Inner:
    def __init__(self):
        self.pos = 0
        self.inner = None

    def next_log_probs(self):
        return lp_at(self.pos)

    def push_unscored(self, t):
        self.pos += 1


def spell(w):
    return [V] + [V + 2 + O.sym(c) for c in w] + [V + 1]


TAB = {"match": {"yes": 9, "no": 1}, "mismatch": {"no": 7, "yes": 1, "maybe": 2}, "unknown": {"no": 1}}
SESS = [
    # tokens; reads by word index: [lam, {value: p}]; answer reads by word index: [lam_bool, status]
    {"tokens": [idx["answer"], idx[":"]] + spell("347") + [idx["<end>"], idx["the"]],
     "reads": {2: [0.6, {"347": 0.5, "12": 0.3, "-5": 0.1, "-348": 0.1}]}, "answers": {}},
    {"tokens": [idx["answer"], idx[":"], idx["-"]] + spell("348") + [idx["<end>"]],
     "reads": {2: [0.7, {"347": 0.5, "12": 0.2, "-5": 0.1, "-348": 0.2}]}, "answers": {}},
    {"tokens": [idx["answer"], idx[":"], idx["-"], idx["5"], idx["<end>"], idx["a"]],
     "reads": {2: [0.3, {"-5": 0.6, "-348": 0.4}], 4: [0.9, {"12": 1.0}]}, "answers": {}},
    {"tokens": [idx["answer"], idx[":"], idx["12"], idx["<end>"]] + spell("34") + [idx["a"]],
     "reads": {2: [0.05, {"12": 1.0}], 4: [0.5, {"34": 0.2, "347": 0.8}]}, "answers": {}},
    {"tokens": [idx["is"], idx["a"], idx["?"], idx["answer"], idx[":"], idx["yes"], idx["<end>"], idx["no"]],
     "reads": {5: [0.4, {"3": 1.0}]}, "answers": {5: [0.8, "match"], 6: [0.5, "mismatch"], 7: [0.02, "match"], 2: [0.3, "unknown"]}},
    {"tokens": [idx["answer"], idx[":"]] + spell("1x7") + spell("12") + [idx["<end>"]],
     "reads": {2: [0.9, {"137": 0.5, "1": 0.5}], 3: [0.9, {"12": 0.5, "125": 0.5}]}, "answers": {}},
]
out["session"] = {"base": BASE, "symbols": O.SYMS, "fallback": len(O.CHARS), "min_lam": 0.1, "post_mu": 0.8, "table": TAB,
                  "smoothing": 0.5, "runs": []}
be = NR.NumReadBackend.__new__(NR.NumReadBackend)
be.END, be.SPELL, be.EOW, be.C0 = idx["<end>"], V, V + 1, V + 2
be.inner = SS(); be.inner.base_index = idx
be.inv = {i: w for w, i in idx.items()}
be.min_lam, be.post_mu = 0.1, 0.8
be.bool = {"tab": TAB}
for case in SESS:
    s = NR._NS(be, Inner())
    reads, answers = case["reads"], case["answers"]
    be.lam = lambda key, s=s, reads=reads: reads.get(len(s.words), [0.0, {}])[0]
    s.pnum = lambda s=s, reads=reads: dict(reads.get(len(s.words), [0.0, {}])[1])
    be.lam_bool = lambda key, s=s, answers=answers: answers.get(len(s.words), [0.0, None])[0]
    BR.status = lambda ss, q, s=s, answers=answers: answers.get(len(s.words), [0.0, None])[1]
    rows = []
    for t in case["tokens"]:
        o = s.next_log_probs()
        rows.append([[int(j), float(o[j])] for j in np.flatnonzero(np.isfinite(o))])
        s.push_unscored(t)
    out["session"]["runs"].append({"tokens": case["tokens"], "reads": {str(k): [v[0], list(v[1].items())] for k, v in reads.items()},
                                   "answers": {str(k): v for k, v in answers.items()}, "words": s.words, "out": rows})
print(json.dumps(out))
