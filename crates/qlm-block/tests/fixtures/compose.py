"""Generates compose.json: reference runs of the mask evidence term (qlm_block::compose::MaskEvidence)
from the numpy reference q-lm-arch v6/entcons.py, session class _ES run unchanged, over synthetic
documents with a fixed seed.

The reference's backend is replaced by a stand-in holding a synthetic name mask and coefficients,
and its inner model by a stand-in session whose log-probabilities are a formula of the position
(raw_j = 3 sin(0.37 j + 0.1 pos), normalised, as slot_state.py), so the test can rebuild them.
Every position's output distribution is recorded.

    QLM_ARCH=<q-lm-arch checkout> python3 compose.py > compose.json
"""
import json, os, sys, types

import numpy as np

sys.path.insert(0, os.path.join(os.environ["QLM_ARCH"], "v6"))
import entcons as E  # noqa: E402

V, END = 30, 29
rng = np.random.default_rng(20261208)
names = np.zeros(V, bool); names[rng.choice(V - 1, size=8, replace=False)] = True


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
    return [int(x) for x in rng.integers(0, V - 1, size=int(rng.integers(2, 7)))] + [END]


docs = [[t for _ in range(int(rng.integers(2, 6))) for t in sentence()] for _ in range(10)]
docs.append([END, END, 3, END])  # empty sentences count as completed
CONFIGS = {"fitted": (-1.7703531018843903, 0.11915560374863188), "boost_old": (0.5, 2.0)}
out = {"source": "q-lm-arch v6/entcons.py _ES (unchanged) on synthetic data; seed 20261208", "vocab": V, "end": END,
       "mask": names.tolist(), "configs": {}}
for name, (gn, go) in CONFIGS.items():
    be = types.SimpleNamespace(END=END, names=names, gn=gn, go=go, gc=0.0)
    runs = []
    for d in docs:
        s = E._ES(be, Inner())
        steps = []
        for t in d:
            steps.append({"tok": t, "out": [float(x) for x in np.asarray(s.next_log_probs())]})
            s.push_unscored(t)
        runs.append(steps)
    out["configs"][name] = {"g_new": gn, "g_old": go, "runs": runs}
print(json.dumps(out))
