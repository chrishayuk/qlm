"""Generates span_copy.json: reference runs of the gated two-read span copy
(qlm_block::span_copy) from the numpy reference q-lm-arch v6/eptr_backend.py, session class
_Session run unchanged, over synthetic documents with a fixed seed.

The reference's backend is replaced by a stand-in holding synthetic data (salience; END, UNK
and DOT ids) and its model by a stand-in session whose log-probabilities are a formula of the
position (raw_j = 3 sin(0.37 j + 0.1 pos), normalised), so the test can rebuild them. Each
configuration records the reference's output distribution at every position.

    QLM_ARCH=<q-lm-arch checkout> python3 span_copy.py > span_copy.json
"""
import json, os, sys, types

import numpy as np

sys.path.insert(0, os.path.join(os.environ["QLM_ARCH"], "v6"))
import eptr_backend as E  # noqa: E402

V, END, UNK, DOT = 30, 29, 28, 27
rng = np.random.default_rng(20261207)
sal = np.r_[rng.uniform(0.0, 4.0, size=V - 1), 0.0]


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


def sentence():
    s = rng.choice(np.r_[np.arange(14), [UNK]], size=int(rng.integers(2, 7))).tolist()
    return [int(x) for x in s] + [DOT, END]


docs = [[t for _ in range(int(rng.integers(3, 9))) for t in sentence()] for _ in range(7)]

BASE = dict(gamma=2.0, gamma_hi=None, hops=2, rho=0.5, kv=True, recency=0.0, topk=0, zerosum=True, carry=False,
            names_not_values=False, sharp=True, resolve=False, k1_gate=1.0)
CONFIGS = {
    "h2g2": BASE,  # the candidate ekv-zs-sharp-h2g2
    "loglinear_three_reads_recency_carry": dict(BASE, hops=3, rho=0.7, zerosum=False, recency=0.3, carry=True, kv=False),
    "no_gate_gamma_hi": dict(BASE, sharp=False, gamma_hi=4.0, hops=1),
    "gate_hi_single": dict(BASE, gamma_hi=3.5, k1_gate=0.6),
}

out = {"source": "q-lm-arch v6/eptr_backend.py _Session (unchanged) on synthetic data; seed 20261207", "vocab": V,
       "end": END, "unk": UNK, "dot": DOT, "salience": sal.tolist(), "docs": docs, "configs": {}}
for name, c in CONFIGS.items():
    be = types.SimpleNamespace(END=END, unk=UNK, dot=DOT, n_vocab=V, sal=sal, **c)
    runs = []
    for d in docs:
        s = E._Session(be, Inner())
        outs = []
        for t in d:
            outs.append([float(x) for x in np.asarray(s.next_log_probs())])
            s.push_unscored(t)
        runs.append(outs)
    out["configs"][name] = dict(c, runs=runs)
print(json.dumps(out))
