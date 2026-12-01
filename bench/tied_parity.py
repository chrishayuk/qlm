"""Parity and convergence of the native soft-tied readout objective
(qlm.linear_grouped_tied_nll_grad) against the numpy reference, on the real 1k states.

Reference: q-lm v6/pread.py `fit_tied_grouped` (its `fg` is copied below verbatim apart from
names), and the overnight full-vocabulary fits in q-lm docs/tables/explore/tie-ctrl-1k.json.
The states come from q-lm v6/lcurve.py's own definitions (executed up to its run loop, with its
log calls disabled, so nothing is written under q-lm).

    python3 bench/tied_parity.py --mode parity     # kernel vs numpy fg at the optimum, 0, random
    python3 bench/tied_parity.py --mode converge   # L-BFGS driven by the kernel alone, from 0

The module is taken from target/pyrepr (or QLM_REPR). Results: bench/results/tied-{mode}-1k.json.
"""
import argparse, json, os, sys, time

import numpy as np
from scipy.optimize import minimize

QLM_DIR = os.path.expanduser("~/chris-source/esoteric/q-lm")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("QLM_REPR", os.path.join(HERE, "..", "target", "pyrepr"))
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["parity", "converge"], default="parity")
args = ap.parse_args()
OUT = os.path.join(HERE, "results", f"tied-{args.mode}-1k.json")

os.chdir(QLM_DIR)
V6 = os.path.join(QLM_DIR, "v6")
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000",
            "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
src = open(os.path.join(V6, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0]
src = src.replace("e.log(", "(lambda *a, **k: None)(")
G = {"__file__": os.path.join(V6, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(src, os.path.join(V6, "lcurve.py"), "exec"), G)
sys.path.insert(0, V6)
import pread  # noqa: E402

qlm, DATA, states, NP, V, D, EMB0, e = (G[k] for k in ("qlm", "DATA", "states", "NP", "V", "D", "EMB", "e"))
assert hasattr(qlm, "linear_grouped_tied_nll_grad"), f"{qlm.__file__} has no tied kernel"
V1 = V + 1
ET = np.ascontiguousarray(EMB0[:V1].T)
yr = DATA["ro"]["y"]
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
seen_tr = np.flatnonzero(counts[:V] > 0)
PS = ET.copy()
PS[:, seen_tr] = ET[:, np.random.default_rng(4).permutation(seen_tr)]
REF = json.load(open("docs/tables/explore/tie-ctrl-1k.json"))
LC = LB = 1e-5
ARMS = {"U": np.zeros(NP), "BC": np.load("runs/explore/attreg-BC-1e-02-1e-03-r1-p.npy")}
CASES = [("U", "tied", ET, True), ("U", "untied_same_penalty", ET, False),
         ("U", "shuffled_prior", PS, True), ("BC", "tied", ET, True)]


def grouping(y, P):
    """As pread.fit_tied_grouped: seen classes first, then one group per distinct unseen prior."""
    seen = np.bincount(y, minlength=V1) > 0
    S, un = np.flatnonzero(seen), np.flatnonzero(~seen)
    _, first, inv = np.unique(np.ascontiguousarray(P[:, un].T), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    remap = np.full(V1, -1)
    remap[S] = np.arange(len(S))
    mult = np.ones(len(S) + len(first))
    mult[len(S):] = np.bincount(inv, minlength=len(first))
    col = np.empty(V1, int)
    col[S] = np.arange(len(S))
    col[un] = len(S) + inv
    return remap[y], mult, np.hstack([P[:, S], P[:, un[first]]]), col


def ref_fg(X, yc, mult, Pc, lt, th, beta_free):
    """pread.fit_tied_grouped's fg (sqrtm=True)."""
    Vc = len(mult)
    r, off = 1.0 / np.sqrt(mult), np.log(mult)
    nW = (2 * D + 1) * Vc
    T = th[:nW].reshape(2 * D + 1, Vc)
    beta = th[nW] if beta_free else 0.0
    Wp = T[:-1] * r
    bt = T[-1] * r + off
    f, g = qlm.linear_nll_grad(X, yc, np.ascontiguousarray(np.vstack([Wp, bt])))
    g = np.array(g)
    C, R, b2 = Wp[:D], Wp[D:] - beta * Pc, bt - off
    f += 0.5 * float((mult * (LC * (C * C).sum(0) + lt * (R * R).sum(0) + LB * b2 * b2)).sum())
    g[:D] += LC * mult * C
    g[D:2 * D] += lt * mult * R
    g[-1] += LB * mult * b2
    g *= r
    gb = -lt * float((mult * (R * Pc).sum(0)).sum()) if beta_free else 0.0
    return f, g, gb


out = {"module": qlm.__file__, "mode": args.mode}
for arm, kind, P, bf in CASES:
    if args.mode == "converge" and not bf:
        continue
    X = np.ascontiguousarray(states(DATA["ro"], ARMS[arm]))
    lt = REF[arm]["chosen_lam_t"]
    yc, mult, Pc, col = grouping(yr, P)
    Vc = len(mult)
    Pk = np.ascontiguousarray(np.vstack([np.zeros((D, Vc)), Pc]))
    lam = np.array([LC] * D + [lt] * D)
    y64 = yc.astype(np.int64)

    def kern(th, beta):
        f, g, gb = qlm.linear_grouped_tied_nll_grad(
            X, y64, np.ascontiguousarray(th[:-1].reshape(2 * D + 1, Vc)), mult, lam, LB, Pk, beta, True)
        return f, np.asarray(g), gb

    ref = REF[arm][kind]
    res = {"lam_t": lt, "groups": Vc, "largest_group": float(mult.max()), "ref_objective": ref["objective"]}
    if args.mode == "parity":
        _, _, th, rec = pread.fit_tied_grouped(qlm, X, yr, V1, P, LC, lt, LB, beta_free=bf)
        res["fit_objective"] = rec["objective"]
        rng = np.random.default_rng(1)
        for name, p in {"optimum": th.ravel(), "zero": np.zeros(th.size), "random": 0.3 * rng.standard_normal(th.size)}.items():
            p = p.copy()
            if not bf:
                p[-1] = 0.0
            f0, g0, gb0 = ref_fg(X, yc, mult, Pc, lt, p, bf)
            f1, g1, gb1 = kern(p, p[-1])
            res[name] = {"f_rel": abs(f1 - f0) / abs(f0), "g_max_abs": float(np.abs(g1 - g0).max()),
                         "g_max_numpy": float(np.abs(g0).max()), "gbeta_abs": abs(gb1 - gb0)}
            assert res[name]["f_rel"] <= 1e-12 and res[name]["g_max_abs"] <= 1e-12 * max(1.0, res[name]["g_max_numpy"]), res[name]
    else:
        def fg(th):
            f, g, gb = kern(th, th[-1])
            return f, np.concatenate([g.ravel(), [gb]])

        t0 = time.time()
        r = minimize(fg, np.zeros((2 * D + 1) * Vc + 1), jac=True, method="L-BFGS-B",
                     options={"maxiter": 3000, "maxcor": 20, "gtol": 1e-7, "ftol": 1e-14, "maxfun": 6000})
        secs = time.time() - t0
        beta = float(r.x[-1])
        W = np.ascontiguousarray((r.x[:-1].reshape(2 * D + 1, Vc) / np.sqrt(mult))[:, col])
        # the FULL, ungrouped objective and gradient at the expanded solution
        f, g = qlm.linear_nll_grad(X, yr, W)
        g = np.array(g)
        R = W[D:2 * D] - beta * P
        f += 0.5 * (LC * (W[:D] ** 2).sum() + lt * (R ** 2).sum() + LB * (W[-1] ** 2).sum())
        g[:D] += LC * W[:D]
        g[D:2 * D] += lt * R
        g[-1] += LB * W[-1]
        full_g = float(max(np.abs(g).max(), abs(lt * (R * P).sum())))
        res.update({"stop": str(r.message), "iterations": int(r.nit), "seconds": secs, "objective_full": float(f),
                    "objective_minus_ref": float(f - ref["objective"]), "beta": beta, "ref_beta": ref["beta"],
                    "full_grad_max": full_g, "complete": bool("CONVERGENCE" in str(r.message) and full_g <= 1e-5)})
    out[f"{arm} {kind}"] = res
    print(f"{arm} {kind}: {json.dumps(res)}", flush=True)
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
