"""The interaction block through the Python bindings (qlm.Interaction, BlockModel.with_interaction)
against the numpy reference, q-lm v6/block2.py (arm INT), at the research sizes (192 -> rank 32 -> 128):
- outputs and the gradients of P, R, O equal block2.forward / block2.backward on random states;
- the state credit equals the chain rule written out in numpy;
- with the fitted research block (runs/explore/blk001-INT.npy and blk001-norm.npz, if present) the
  same holds on states drawn at its own column statistics;
- a BlockModel with the block: session logits equal the readout of the base states plus the block's
  output, computed in numpy; a zero output map leaves the model unchanged;
- refusals: shapes, non-finite values, a block of another width.

    QLM_RESEARCH=../esoteric/q-lm python python/tests/test_interaction.py [--ckpt DIR]
"""
import argparse, os, sys

import numpy as np
import qlm

R = os.path.abspath(os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(R, "v6"))
import block2 as K  # noqa: E402  (the numpy reference)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(R, "ckpt", "ctx100k-ro30000-H1@3+K4@3-coopFR"))
args = ap.parse_args()
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def raises(f, what):
    try:
        f()
    except ValueError:
        check(True, what)
        return
    check(False, what + " (no ValueError)")


def rel(a, b):
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-300))


def compare(x, mu, sd, theta, tag):
    """Engine against block2 on states x (n x 192) with parameters theta (block2's flat layout)."""
    n = len(x)
    S = (x - mu) / sd
    pr = K.Pairs([], [], n)
    o, c, th = K.forward("INT", theta, S, pr, keep=True)
    G = np.random.default_rng(7).standard_normal((n, K.DO)) / n
    ref = K.unpack("INT", K.backward("INT", S, pr, c, th, G))
    dz = G @ th["O"].T
    ref_state = ((dz * c["a2"]) @ th["P"].T + (dz * c["a1"]) @ th["R"].T) / sd
    blk = qlm.Interaction(np.ascontiguousarray(th["P"]), np.ascontiguousarray(th["R"]), np.ascontiguousarray(th["O"]), mu, sd)
    out = blk.outputs(np.ascontiguousarray(x))
    g = blk.grads(np.ascontiguousarray(x), np.ascontiguousarray(G))
    worst = {"out": rel(out, o), "dP": rel(g["p"], ref["P"]), "dR": rel(g["r"], ref["R"]), "dO": rel(g["o"], ref["O"]),
             "dx": rel(g["state"], ref_state)}
    print(f"  {tag}: max relative differences {worst}")
    check(max(worst.values()) < 1e-11, f"{tag}: outputs and credit equal block2 (worst {max(worst.values()):.1e})")
    return blk


assert (K.DS, K.DO, K.M) == (192, 128, 32), "the reference sizes"
rng = np.random.default_rng(3)
x = rng.standard_normal((500, K.DS)) * 1.5 + 0.2
mu, sd = x.mean(0), x.std(0) + 1e-8
theta = 0.2 * rng.standard_normal(2 * K.DS * K.M + K.M * K.DO)
blk = compare(x, mu, sd, theta, "random block")
check((blk.din, blk.rank, blk.dout, blk.at) == (192, 32, 128, 0), "sizes are reported")

fit, norm = os.path.join(R, "runs/explore/blk001-INT.npy"), os.path.join(R, "runs/explore/blk001-norm.npz")
if os.path.exists(fit) and os.path.exists(norm):
    nz = np.load(norm)
    xs = nz["mu"] + nz["sd"] * rng.standard_normal((500, K.DS))
    fitted = compare(xs, nz["mu"], nz["sd"], np.load(fit), "fitted block (blk001-INT)")
else:
    fitted = None
    print("  (the fitted research block is not present; skipped)")

m = qlm.BlockModel(args.ckpt)
check(m.width == K.DS, "the checkpoint's state width is the block's")
W = np.asarray(m.readout())
seqs = [[int(t) for t in rng.integers(0, m.v, size=int(n))] + [m.v] for n in (3, 7, 12)]
X, _ = m.states(seqs)
use = fitted or blk
mi = m.with_interaction(use)
Xi, _ = mi.states(seqs)
ref = np.array(X)
ref[:, :K.DO] += use.outputs(np.ascontiguousarray(X))
check(float(np.abs(Xi - ref).max()) == 0.0, "a model's finished states are its base states plus the block's output")
worst, o = 0.0, 0
for s in seqs:
    ses = mi.session()
    for t, y in enumerate(s):
        z = np.asarray(ses.next_logits()[0])
        worst = max(worst, float(np.abs(z - (ref[o + t] @ W[:-1] + W[-1])).max()))
        ses.push(y)
    o += len(s)
check(worst < 1e-10, f"session logits equal the numpy readout of the finished states (worst {worst:.1e})")
th = K.unpack("INT", theta)
zero = qlm.Interaction(np.ascontiguousarray(th["P"]), np.ascontiguousarray(th["R"]), np.zeros((K.M, K.DO)), mu, sd)
check(float(np.abs(np.asarray(m.with_interaction(zero).states(seqs)[0]) - X).max()) == 0.0, "a zero output map leaves the model unchanged")
check(float(np.abs(np.asarray(mi.with_interaction(None).states(seqs)[0]) - X).max()) == 0.0, "with_interaction(None) removes the block")

P, Rm, O = (np.ascontiguousarray(th[k]) for k in ("P", "R", "O"))
raises(lambda: qlm.Interaction(P, Rm[:, :5].copy(), O, mu, sd), "P and R of different shapes are refused")
raises(lambda: qlm.Interaction(P, Rm, O, mu[:-1], sd), "mu of another length is refused")
raises(lambda: qlm.Interaction(P, Rm, O, mu, np.zeros_like(sd)), "a zero scale is refused")
raises(lambda: qlm.Interaction(P, Rm, O, mu, sd, at=100), "an output outside the state is refused")
bad = P.copy()
bad[0, 0] = np.nan
raises(lambda: qlm.Interaction(bad, Rm, O, mu, sd), "a non-finite matrix is refused")
raises(lambda: blk.outputs(np.zeros((2, 5))), "states of another width are refused")
raises(lambda: blk.grads(np.ascontiguousarray(x), np.zeros((3, K.DO))), "credit of another length is refused")
raises(lambda: m.with_interaction(qlm.Interaction(P[:5].copy(), Rm[:5].copy(), O[:, :3].copy(), mu[:5], sd[:5])), "a block of another width is refused by the model")

print("FAILED: " + "; ".join(fails) if fails else "all interaction checks passed")
sys.exit(1 if fails else 0)
