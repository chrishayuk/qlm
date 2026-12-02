"""Does per-row scaling reduce L-BFGS iterations on the 10k soft-tied readout?

Per-row scaling needs no kernel change. With W[k] = s_k V[k] for the weight rows:
x . W = (x * s) . V, and lam_k/2 (W[k] - beta P[k])^2 = (lam_k s_k^2)/2 (V[k] - beta P[k]/s_k)^2.
So the kernel runs unchanged on X' = X * s, lam'_k = lam_k s_k^2, P'_k = P_k / s_k. The bias row
(x = 1) is not scaled. The optimum is the same point in W; only the coordinates L-BFGS sees change.

Problem: q-lm's 10k BC (runs/explore/t10-BC-p.npy) at lam_w = lam_t = 1e-6, lam_b = 1e-5, beta free,
grouped as in pread.fit_tied_grouped, cold from zero. Arms: none (the sqrt(m) rescale only), block
(one s per block, 1 / rms of that block's inputs), row (s_k = 1 / rms of input k). Every arm is judged
on the FULL ungrouped objective in W coordinates (complete if its max |gradient| <= 1e-5), and by the
iterations needed to come within 1e-9 of the best final objective.

    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/tied_precond.py [--arms none,block,row]

Results: bench/results/tied-precond-10k.json (written after every arm).
"""
import argparse, json, os, sys, time

import numpy as np
from scipy.optimize import minimize

QLM_DIR = os.path.expanduser("~/chris-source/esoteric/q-lm")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("QLM_REPR", os.path.join(HERE, "..", "target", "pyrepr"))
ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="none,block,row")
ap.add_argument("--maxiter", type=int, default=4000)
args = ap.parse_args()
OUT = os.path.join(HERE, "results", "tied-precond-10k.json")

os.chdir(QLM_DIR)
V6 = os.path.join(QLM_DIR, "v6")
sys.argv = ["lcurve.py", "--tag", "explore-pen-10k", "--d", "32", "--rep", "10000", "--att", "10000",
            "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
src = open(os.path.join(V6, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0]
src = src.replace("e.log(", "(lambda *a, **k: None)(")
G = {"__file__": os.path.join(V6, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(src, os.path.join(V6, "lcurve.py"), "exec"), G)
qlm, DATA, states, V, D, EMB0 = (G[k] for k in ("qlm", "DATA", "states", "V", "D", "EMB"))
assert hasattr(qlm, "linear_grouped_tied_nll_grad"), qlm.__file__
V1 = V + 1
P = np.ascontiguousarray(EMB0[:V1].T)
LW, LT, LB = 1e-6, 1e-6, 1e-5
y = DATA["ro"]["y"]
X = np.ascontiguousarray(states(DATA["ro"], np.load("runs/explore/t10-BC-p.npy")))

seen = np.bincount(y, minlength=V1) > 0
S, un = np.flatnonzero(seen), np.flatnonzero(~seen)
_, first, inv = np.unique(np.ascontiguousarray(P[:, un].T), axis=0, return_index=True, return_inverse=True)
inv = np.asarray(inv).ravel()
remap = np.full(V1, -1)
remap[S] = np.arange(len(S))
yc = remap[y].astype(np.int64)
mult = np.ones(len(S) + len(first))
mult[len(S):] = np.bincount(inv, minlength=len(first))
col = np.empty(V1, int)
col[S] = np.arange(len(S))
col[un] = len(S) + inv
Pc = np.hstack([P[:, S], P[:, un[first]]])
Vc = len(mult)
Pk = np.vstack([np.zeros((D, Vc)), Pc])
lam = np.array([LW] * D + [LT] * D)
rms = np.sqrt((X ** 2).mean(0))
SCALES = {"none": np.ones(2 * D),
          "block": np.r_[np.full(D, 1 / np.sqrt((rms[:D] ** 2).mean())), np.full(D, 1 / np.sqrt((rms[D:] ** 2).mean()))],
          "row": 1 / rms}
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
out.update({"problem": "10k BC tied, lam_w = lam_t = 1e-6, lam_b = 1e-5, cold from zero", "rows": int(len(y)),
            "groups": int(Vc), "largest_group": float(mult.max()), "input_rms": [float(a) for a in rms], "module": qlm.__file__})


def full_check(W, beta):
    f, g = qlm.linear_nll_grad(X, y, W)
    g = np.array(g)
    R = W[D:2 * D] - beta * P
    f += 0.5 * (LW * (W[:D] ** 2).sum() + LT * (R ** 2).sum() + LB * (W[-1] ** 2).sum())
    g[:D] += LW * W[:D]
    g[D:2 * D] += LT * R
    g[-1] += LB * W[-1]
    return float(f), float(max(np.abs(g).max(), abs(LT * (R * P).sum())))


for arm in args.arms.split(","):
    s = SCALES[arm]
    Xs = np.ascontiguousarray(X * s)
    lams = lam * s ** 2
    Ps = np.ascontiguousarray(Pk / s[:, None])
    trace = []
    last = {}

    def fg(th):
        f, g, gb = qlm.linear_grouped_tied_nll_grad(
            Xs, yc, np.ascontiguousarray(th[:-1].reshape(2 * D + 1, Vc)), mult, lams, LB, Ps, th[-1], True)
        last["f"] = f
        return f, np.concatenate([np.asarray(g).ravel(), [gb]])

    t0 = time.time()
    r = minimize(fg, np.zeros((2 * D + 1) * Vc + 1), jac=True, method="L-BFGS-B", callback=lambda _: trace.append(last["f"]),
                 options={"maxiter": args.maxiter, "maxcor": 20, "gtol": 1e-7, "ftol": 1e-15, "maxfun": 2 * args.maxiter})
    secs = time.time() - t0
    T = r.x[:-1].reshape(2 * D + 1, Vc) / np.sqrt(mult)
    T[:-1] *= s[:, None]
    W = np.ascontiguousarray(T[:, col])
    f, gmax = full_check(W, float(r.x[-1]))
    out[arm] = {"stop": str(r.message), "iterations": int(r.nit), "evaluations": int(r.nfev), "seconds": secs,
                "objective_full": f, "beta": float(r.x[-1]), "full_grad_max": gmax, "complete": bool(gmax <= 1e-5),
                "trace": trace}
    json.dump(out, open(OUT, "w"))
    print(f"{arm}: {r.nit} it, {r.nfev} ev, {secs:.0f}s, objective {f:.12f}, beta {r.x[-1]:.4f}, full grad {gmax:.1e}; {r.message}", flush=True)

best = min(out[a]["objective_full"] for a in SCALES if a in out)
for a in SCALES:
    if a in out:
        tr = np.array(out[a]["trace"])
        hit = np.flatnonzero(tr - best <= 1e-9)
        out[a]["iterations_to_1e-9"] = int(hit[0] + 1) if len(hit) else None
        out[a]["iterations_to_1e-7"] = int(np.flatnonzero(tr - best <= 1e-7)[0] + 1) if (tr - best <= 1e-7).any() else None
        print(a, "iterations to within 1e-9 of the best:", out[a]["iterations_to_1e-9"], "; 1e-7:", out[a]["iterations_to_1e-7"])
json.dump(out, open(OUT, "w"), indent=1)
