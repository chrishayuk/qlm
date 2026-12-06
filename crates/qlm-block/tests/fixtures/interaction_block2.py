"""Generates interaction_block2.json: reference vectors for the interaction block
(qlm_block::interact, fit::interact) from the numpy reference, q-lm v6/block2.py (arm INT),
at small sizes with a fixed seed. The reference code is run unchanged; only its size constants
are set.

    QLM_RESEARCH=<q-lm checkout> python3 interaction_block2.py > interaction_block2.json
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ["QLM_RESEARCH"], "v6"))
import block2 as K  # noqa: E402

DIN, RANK, DOUT, N = 7, 3, 4, 6
K.DS, K.DO, K.M = DIN, DOUT, RANK
rng = np.random.default_rng(20261206)
x = rng.standard_normal((N, DIN)) * 2.0 + 0.5
mu, sd = x.mean(0), x.std(0) + 1e-8
S = (x - mu) / sd
theta = 0.7 * rng.standard_normal(2 * DIN * RANK + RANK * DOUT)  # P, R, O in shapes() order
G = rng.standard_normal((N, DOUT))
pr = K.Pairs([], [], N)
o, c, th = K.forward("INT", theta, S, pr, keep=True)
grad = K.backward("INT", S, pr, c, th, G)
g = K.unpack("INT", grad)
dz = G @ th["O"].T
state = ((dz * c["a2"]) @ th["P"].T + (dz * c["a1"]) @ th["R"].T) / sd  # dL/dx: the chain rule through S
flat = lambda a: [float(v) for v in np.asarray(a).ravel()]  # noqa: E731
print(json.dumps({
    "source": "q-lm v6/block2.py forward/backward, arm INT; seed 20261206",
    "din": DIN, "rank": RANK, "dout": DOUT, "rows": N,
    "x": flat(x), "mu": flat(mu), "sd": flat(sd),
    "p": flat(th["P"]), "r": flat(th["R"]), "o": flat(th["O"]),
    "g": flat(G), "out": flat(o),
    "grad_p": flat(g["P"]), "grad_r": flat(g["R"]), "grad_o": flat(g["O"]), "grad_state": flat(state),
}))
