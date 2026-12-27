"""Parity of the native HMM's forward pass (qlm.Hmm) with q-lm/v5/hmm.py, to 1e-12 relative (numpy sums in BLAS
order). The engine no longer fits an HMM: the reference fits it here.

    .venv/bin/python python/tests/test_hmm_parity.py
"""
import os, sys

import numpy as np

RESEARCH = os.environ.get("QLM_RESEARCH", os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(RESEARCH, "v2"))
sys.path.insert(0, os.path.join(RESEARCH, "v5"))
import core, hmm  # noqa: E402
import qlm  # noqa: E402

core.setup(os.path.join(RESEARCH, "data/ts"), 10000)
hard, C, _ = core.learn(np.arange(core.V), 256, 1)
enc = core.enc[:1000]
quiet = lambda *a: None
fails = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


pi0, A0, E0 = hmm.train(enc, core.V, hard, C, 0, log=quiet)
pi1, A1, E1 = hmm.train(enc, core.V, hard, C, 1, log=quiet)
h = qlm.Hmm(pi1, A1, E1)
rel = lambda x, y: float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-300)))
ref = hmm.HMM(pi1, A1, E1, core.wid)
dev = [[core.wid[w] for w in s] + [core.END] for s in core.dev[:200]]
worst = 0.0
for ids in dev:
    post_p, pr_p = ref.forward(ids)
    post_r, pr_r = h.forward(ids)
    worst = max(worst, rel(np.array(pr_r), np.array(pr_p)), rel(post_r, np.array(post_p)))
check("forward pass: token probabilities and role posteriors on 200 dev sentences", worst < 1e-12, f"(worst {worst:.1e})")
fd = h.full_dist(dev[0][:5])
check("full distribution sums to 1", abs(fd.sum() - 1) < 1e-12, f"({fd.sum():.15f})")
print("FAILED: " + ", ".join(fails) if fails else "HMM PARITY OK (to 1e-12)")
sys.exit(1 if fails else 0)
