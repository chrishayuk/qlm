"""Generates exact_memory.json: reference tables and distributions for the exact-context memory
(qlm_block::exact) and the distribution mixtures (qlm_block::mix), from the numpy reference
q-lm-arch v6/ngram5.py (build, NGram5.dist; order 5, D 0.75, floor 0.01, 14-bit keys) and the
mixture expressions of v6/ngram.py (_MixSession.next_log_probs), on a synthetic token stream
with a fixed seed.

The reference build is run unchanged: its tokenizer (lamdev.load) is replaced by a stand-in that
reads integer ids, and its training text by a synthetic file of such ids (one sentence per line,
END appended per line, as the reference does). The vocabulary is 10000 ids (END = 9999) so its
keys use 14 bits, as the reference's do.

    QLM_ARCH=<q-lm-arch checkout> python3 exact_memory.py > exact_memory.json
"""
import json, os, sys, tempfile, types

import numpy as np

sys.path.insert(0, os.path.join(os.environ["QLM_ARCH"], "v6"))
import ngram5  # noqa: E402

END = 9999
rng = np.random.default_rng(20261207)
# Zipf-like unigram over 40 word ids, plus a few rare ids; sentences of 3-12 words.
ids = np.r_[np.arange(40), [500, 777, 4321]]
pz = 1.0 / np.arange(1, len(ids) + 1) ** 1.1
pz /= pz.sum()
sents = [rng.choice(ids, size=int(rng.integers(3, 13)), p=pz).tolist() for _ in range(400)]

stub = types.ModuleType("lamdev")
stub.load = lambda spec: types.SimpleNamespace(END=END, encode=lambda line: [int(x) for x in line.split()])
sys.modules["lamdev"] = stub
tmp = tempfile.mkdtemp()
os.makedirs(os.path.join(tmp, "data/ts"))
os.makedirs(os.path.join(tmp, "v6"))
with open(os.path.join(tmp, "data/ts/train.txt"), "w") as f:
    for s in sents:
        f.write(" ".join(map(str, s)) + "\n")
ngram5.HERE = os.path.join(tmp, "v6")
out = os.path.join(tmp, "kn5.npz")
ngram5.build("unused", out)
z = np.load(out)
ng = ngram5.NGram5(out)

stream = []
for s in sents:
    stream += s + [END]

# Histories: suffixes of the stream (seen contexts), random id sequences (unseen), short ones.
hist = []
for _ in range(30):
    i = int(rng.integers(0, len(stream) - 6))
    hist.append(stream[i:i + int(rng.integers(0, 7))])
for _ in range(10):
    hist.append(rng.choice(ids, size=int(rng.integers(1, 6))).tolist())
hist += [[], [END], [END, 0], [5000], [5000, 1, 2]]
probe = sorted(set(ids.tolist()) | {END, 41, 5000, 9998})
dists = []
for h in hist:
    p = ng.dist(h)
    dists.append({"history": [int(x) for x in h], "p": [float(p[j]) for j in probe], "sum": float(p.sum())})

# Mixtures (v6/ngram.py _MixSession.next_log_probs), on a real memory distribution and a base
# distribution over the full vocabulary given by a formula (raw_j = 3 sin(0.37 j + phase),
# normalised), so the test can rebuild it; reported at the probe ids.
mixes = []
for i, h in enumerate(hist[:12]):
    phase = 0.5 * i
    lq = 3.0 * np.sin(0.37 * np.arange(END + 1) + phase)
    lq = lq - (lq.max() + np.log(np.exp(lq - lq.max()).sum()))
    pn = ng.dist(h)
    w = float(rng.uniform(0.05, 0.6))
    lam = float(rng.uniform(0.0, 1.0))
    kq = 1 - w
    o = kq * lq + w * np.log(np.maximum(pn, 1e-30)); m = o.max()
    loglin = o - (m + np.log(np.exp(o - m).sum()))
    lin = np.logaddexp(np.log1p(-lam) + lq, np.log(lam) + np.log(np.maximum(pn, 1e-30)))
    mixes.append({"history": [int(x) for x in h], "phase": phase, "w": w, "lam": lam,
                  "loglin": [float(loglin[j]) for j in probe], "linear": [float(lin[j]) for j in probe]})

flat = lambda a: [int(v) for v in np.asarray(a).ravel()]  # noqa: E731
print(json.dumps({
    "source": "q-lm-arch v6/ngram5.py build + NGram5.dist (order 5, D 0.75, floor 0.01); v6/ngram.py mixtures; seed 20261207",
    "vocab": END + 1, "order": 5, "discount": 0.75, "floor": 0.01,
    "stream": stream,
    "tables": [{"ctx": flat(z[f"c{k}"]), "next": flat(z[f"w{k}"]), "count": flat(z[f"n{k}"])} for k in range(1, 6)],
    "probe": probe, "dists": dists, "mixes": mixes,
}))
