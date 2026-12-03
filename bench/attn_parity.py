"""Parity and speed of the native attention step (qlm.AttentionStep) against the numpy reference,
on the learning-curve data (q-lm/v6/lcurve.py's representations and sentences).

The reference functions (pairs, split, attend, states, attn_grad, loss_grad, loss_grad_numpy) are
taken verbatim from lcurve.py's source (by name, with ast) and executed against representations
built exactly as lcurve.py builds them. Nothing is written under q-lm (lcurve.py's own top level
opens logs and run directories, so it is not executed as a whole).

    python3 bench/attn_parity.py --d 32 --rep 1000 --att 1000 --mode parity
    python3 bench/attn_parity.py --d 64 --rep 100000 --att 15000 --mode native   # time + peak RSS only

Modes: parity (both paths, differences and times, in one process), numpy or native (one path
only, so that the process's peak RSS is that path's).
"""
import argparse, ast, json, os, resource, sys, time

import numpy as np

QLM_DIR = os.path.expanduser("~/chris-source/esoteric/q-lm")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "target", "pyrepr"))
import qlm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, required=True)
ap.add_argument("--rep", type=int, required=True)
ap.add_argument("--att", type=int, required=True)
ap.add_argument("--mode", choices=["parity", "numpy", "native"], default="parity")
ap.add_argument("--params", default=None, help="p (.npy); default: seeded random")
ap.add_argument("--W", default=None, help="readout (.npy); default: seeded random")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", default=None)
args = ap.parse_args()

rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
assert qlm.__file__.startswith(os.path.realpath(os.path.join(HERE, ".."))) or "qlm-native-attn" in qlm.__file__, qlm.__file__

# --- data, as qexp.Exp("100k", ...) builds it (read-only) ---
sys.path.insert(0, os.path.join(QLM_DIR, "v2"))
import core  # noqa: E402

core.setup(os.path.join(QLM_DIR, "data/ts"), 100000)
END = len(core.vocab)
train = [[core.wid[w] for w in s] + [END] for s in core.train[:max(args.rep, args.att)]]

# --- representations, as lcurve.py builds them ---
V = len(core.vocab)
E = np.load(os.path.join(QLM_DIR, f"data/ts/embed-{args.rep}-svd-{args.d}.npz"))["matrix"].astype(np.float64)[:V]
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
first = np.array([s[0] for s in train[:args.rep] if s])
st = E[first].mean(0)
EMB = np.vstack([E, np.zeros((1, args.d)), st / np.linalg.norm(st)])
DQ = 16
Eq = EMB[:, :DQ] / np.maximum(np.linalg.norm(EMB[:, :DQ], axis=1, keepdims=True), 1e-12)
EQ = np.ascontiguousarray(np.hstack([Eq, np.ones((len(Eq), 1))]))
Q1, D = EQ.shape[1], EMB.shape[1]
START = EMB.shape[0] - 1
BANDS = (1, 3, 7)
band = lambda dist: 0 if dist <= BANDS[0] else 1 if dist <= BANDS[1] else 2 if dist <= BANDS[2] else 3
seqs = train[:args.att]
base_rss = rss()

# --- the reference's definitions, verbatim from lcurve.py ---
src = open(os.path.join(QLM_DIR, "v6/lcurve.py")).read()
want = {"pairs", "split", "attend", "states", "attn_grad", "loss_grad", "loss_grad_numpy"}
defs = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want]
assert {n.name for n in defs} == want
ACC = {"evals": 0, "positions": 0, "attention_s": 0.0, "vocab_s": 0.0, "gradient_s": 0.0}
G = dict(np=np, time=time, qlm=qlm, EMB=EMB, EQ=EQ, START=START, D=D, Q1=Q1, band=band, ACC=ACC)
exec(compile(ast.Module(body=defs, type_ignores=[]), "lcurve.py (definitions)", "exec"), G)
pairs, split, attend, states, attn_grad, loss_grad = (G[k] for k in ("pairs", "split", "attend", "states", "attn_grad", "loss_grad"))

rng = np.random.default_rng(0)
NP = Q1 * Q1 + 4 + 4 * Q1
p = np.load(args.params) if args.params else 0.5 * rng.standard_normal(NP)
W = np.load(args.W) if args.W else 0.1 * rng.standard_normal((2 * D + 1, V + 1))
assert p.shape == (NP,) and W.shape == (2 * D + 1, V + 1), (p.shape, W.shape)
W = np.ascontiguousarray(W)

lens = np.array([len(s) for s in seqs])
tok = np.concatenate([np.asarray(s, dtype=np.int64) for s in seqs])
offsets = np.r_[0, np.cumsum(lens)].astype(np.int64)
out = {"engine_module": qlm.__file__, "d": D, "rep": args.rep, "att": args.att, "mode": args.mode, "threads": os.cpu_count(),
       "load_average_start": os.getloadavg(), "params": args.params or "seeded random (0.5 N(0,1))",
       "W": args.W or "seeded random (0.1 N(0,1))", "rss_after_data_GB": base_rss}


def best(f, reps=args.reps):
    ts, r = [], None
    for _ in range(reps):
        t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
    return min(ts), ts, r


rel = lambda a, b: float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))

if args.mode in ("parity", "numpy"):
    t = time.perf_counter(); dd = pairs(seqs); out["numpy_pairs_s"] = time.perf_counter() - t
    out["pairs"] = int(len(dd["pos"])); out["positions"] = int(dd["n"])
    M, bb, qb = split(p)
    t_att, _, (al, r) = best(lambda: attend(dd, M, bb, qb))
    X_np = np.ascontiguousarray(np.hstack([EMB[dd["cur"]], r]))
    f_np_, g = qlm.linear_nll_grad_input(X_np, dd["y"], W, D, 2 * D)
    g = np.ascontiguousarray(np.asarray(g) * dd["n"])  # summed credit, as the reference uses it
    t_grad, _, gr_np = best(lambda: attn_grad(dd, al, g))
    t_lg, _, (f_np, lg_np) = best(lambda: loss_grad(p, dd, W))
    out["numpy"] = {"attend_s": t_att, "attn_grad_s": t_grad, "attend_plus_grad_s": t_att + t_grad,
                    "loss_grad_s": t_lg, "rss_peak_GB": rss()}

if args.mode in ("parity", "native"):
    t = time.perf_counter()
    cur = qlm.attn_queries(tok, offsets, START)
    A = qlm.AttentionStep(EMB, EQ, tok, offsets, cur, (1, 3, 7))
    out["native_setup_s"] = time.perf_counter() - t
    out["pairs"], out["positions"] = int(A.pairs), int(A.n)
    t_st, _, X = best(lambda: A.states(p))
    if args.mode == "native":
        f_, g = qlm.linear_nll_grad_input(X, tok, W, D, 2 * D)
        g = np.ascontiguousarray(np.asarray(g) * A.n)
    t_ng, _, gr_n = best(lambda: A.grad(p, g))
    t_nlg, _, (f_n, lg_n) = best(lambda: A.loss_grad(p, W))
    lg_n2 = A.loss_grad(p, W)[1]
    out["native"] = {"states_s": t_st, "grad_s": t_ng, "states_plus_grad_s": t_st + t_ng, "loss_grad_s": t_nlg,
                     "deterministic_repeat": bool(np.array_equal(lg_n, lg_n2)), "rss_peak_GB": rss()}

if args.mode == "parity":
    X_ref = states(dd, p)
    out["parity"] = {
        "states_max_rel_diff": rel(X, X_ref), "states_max_abs_diff": float(np.abs(X - X_ref).max()),
        "attn_grad_max_rel_diff": rel(gr_n, gr_np),
        "loss_numpy_path": f_np, "loss_native": f_n, "loss_rel_diff": abs(f_n - f_np) / abs(f_np),
        "loss_grad_max_rel_diff": rel(lg_n, lg_np),
        "loss_grad_cosine": float(lg_n @ lg_np / np.linalg.norm(lg_n) / np.linalg.norm(lg_np)),
    }
    out["speedup_attention_plus_grad"] = out["numpy"]["attend_plus_grad_s"] / out["native"]["states_plus_grad_s"]
    out["speedup_loss_grad"] = out["numpy"]["loss_grad_s"] / out["native"]["loss_grad_s"]
out["load_average_end"] = os.getloadavg()
print(json.dumps(out, indent=1))
if args.out:
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
