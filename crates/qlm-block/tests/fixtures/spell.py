"""Generates spell.json: reference runs of the open vocabulary (qlm_block::spell) from the numpy
reference q-lm-arch v6/openvocab.py (char_ngram, OVBackend.ngram_cond and session class _OS run
unchanged) over synthetic data with a fixed seed.

The character n-gram is counted by the reference's char_ngram from a synthetic training text
(its ROOT pointed at a temporary directory). The backend is an OVBackend built without its
loader (attributes set directly) and the base model a stand-in session whose log-probabilities
are a formula of the base position (raw_j = 3 sin(0.37 j + 0.1 pos), normalised over V base
ids), so the test can rebuild them.

    QLM_ARCH=<q-lm-arch checkout> python3 spell.py > spell.json
"""
import json, os, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.environ["QLM_ARCH"], "v6"))
import openvocab as O  # noqa: E402

V, UNK = 20, 3
rng = np.random.default_rng(20261207)
letters = "abcdefghijklmnopqrstuvwxyz0123456789"
train_words = ["".join(rng.choice(list(letters[:20]), size=int(rng.integers(2, 9)))) for _ in range(400)]
train_words += ["zorb", "zorbat", "q-x", "eé"]  # non-alphanumeric words are not counted
tmp = tempfile.mkdtemp()
os.makedirs(os.path.join(tmp, "data/ts")); os.makedirs(os.path.join(tmp, "runs/explore"))
with open(os.path.join(tmp, "data/ts/train.txt"), "w") as f:
    for i in range(0, len(train_words), 7):
        f.write(" ".join(train_words[i:i + 7]) + "\n")
O.ROOT = tmp


def base_lp(pos):
    raw = 3.0 * np.sin(0.37 * np.arange(V) + 0.1 * pos)
    return raw - (raw.max() + np.log(np.exp(raw - raw.max()).sum()))


class Inner:
    def __init__(self):
        self.pos = 0

    def next_log_probs(self):
        return base_lp(self.pos)

    def push_unscored(self, t):
        self.pos += 1


def backend(lam, half, beta, order, max_len, skip):
    be = O.OVBackend.__new__(O.OVBackend)
    be.V, be.unk = V, UNK
    be.SPELL, be.EOW, be.C0 = V, V + 1, V + 2
    be.n_vocab = be.C0 + len(O.SYMS)
    be.lam, be.half, be.beta, be.order, be.max_len, be.skip = lam, half, beta, order, max_len, skip
    be.ng = O.char_ngram(be, order)
    be._cache = {}
    return be


oov = ["zorb", "zorbat", "kel", "kelpie", "ab3", "xé", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
docs = []
for _ in range(5):
    d = []
    for _ in range(int(rng.integers(8, 20))):
        if rng.random() < 0.3:
            w = oov[int(rng.integers(0, len(oov)))]
            d += [V] + [V + 2 + O.sym(c) for c in w] + [V + 1]
        else:
            d.append(int(rng.choice([t for t in range(V) if t != UNK])))
    docs.append(d)

CONFIGS = {
    "ov_engine": dict(lam=0.9, half=1e9, beta=40.0, order=5, max_len=24, skip=50),
    "recency_short": dict(lam=0.5, half=3.0, beta=0.0, order=3, max_len=4, skip=0),
    "mostly_copy": dict(lam=0.97, half=10.0, beta=5.0, order=1, max_len=24, skip=10),
}
out = {"source": "q-lm-arch v6/openvocab.py (char_ngram, ngram_cond, _OS unchanged) on synthetic data; seed 20261207",
       "base": V, "unk": UNK, "symbols": O.SYMS, "fallback": len(O.CHARS), "train": open(os.path.join(tmp, "data/ts/train.txt")).read(),
       "docs": docs, "configs": {}}
for name, c in CONFIGS.items():
    be = backend(**c)
    runs = []
    for d in docs:
        s = O._OS(be, Inner())
        outs = []
        for t in d:
            o = s.next_log_probs()
            outs.append([[int(j), float(o[j])] for j in np.flatnonzero(np.isfinite(o))])  # the rest is -inf
            s.push_unscored(t)
        runs.append(outs)
    # the word selection of char_ngram (caller data: the type-weighted rare tail), for the test's own count
    import collections
    freq = collections.Counter()
    for line in open(os.path.join(tmp, "data/ts/train.txt")):
        freq.update(w for w in line.lower().split() if w != "<unk>" and w.isalnum())
    words = [w for w, _ in freq.most_common()[c["skip"]:]]
    out["configs"][name] = dict(c, words=words, tables=sorted([k, [[int(j), float(v[j])] for j in np.flatnonzero(v)]] for k, v in be.ng.items()), runs=runs)
print(json.dumps(out))
