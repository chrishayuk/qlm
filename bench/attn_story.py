"""Story-level synthetic benchmark of the native attention step (STORY-CONTEXT-001's shape):
chunks of ~200 tokens spanning several sentences, every earlier word in the chunk a candidate,
END -> START resets of the query word inside a chunk.

Synthetic vocabulary (V words, d = 64, EQ as lcurve.py builds it), random p and readout credit g.
Each mode runs in its own process so that its peak RSS is its own:

    python3 bench/attn_story.py --mode native --chunks 1000            # ~20M pairs
    python3 bench/attn_story.py --mode native --chunks 1000 --edges 1,3,7,15,31,63
    python3 bench/attn_story.py --mode numpy  --chunks 50              # reference, ~1M pairs
    python3 bench/attn_story.py --mode parity --chunks 20              # native vs reference

The numpy reference here is lcurve.py's pairs/attend/attn_grad (verbatim, by ast), which has no
END -> START reset and 4 bands, so numpy and parity modes use resets off and edges (1, 3, 7);
the memory is the same either way (one row per pair).
"""
import argparse, ast, json, os, resource, sys, time

import numpy as np

QLM_DIR = os.path.expanduser("~/chris-source/esoteric/q-lm")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "target", "pyrepr"))
import qlm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["native", "numpy", "parity"], default="native")
ap.add_argument("--chunks", type=int, default=1000)
ap.add_argument("--chunk-len", type=int, default=200)
ap.add_argument("--V", type=int, default=30000)
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--edges", default="1,3,7")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", default=None)
args = ap.parse_args()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
edges = tuple(int(x) for x in args.edges.split(","))

rng = np.random.default_rng(1)
V, D = args.V, args.d
E = rng.standard_normal((V, D)); E /= np.linalg.norm(E, axis=1, keepdims=True)
st = E[:100].mean(0)
EMB = np.vstack([E, np.zeros((1, D)), st / np.linalg.norm(st)])
Eq = EMB[:, :16] / np.maximum(np.linalg.norm(EMB[:, :16], axis=1, keepdims=True), 1e-12)
EQ = np.ascontiguousarray(np.hstack([Eq, np.ones((len(Eq), 1))]))
Q1, END, START = EQ.shape[1], V, V + 1

# chunks: sentences of 5-30 words (Zipf-ish word ids), END last, cut at the chunk length
chunks = []
for _ in range(args.chunks):
    c = []
    while len(c) < args.chunk_len:
        c += list(np.minimum(rng.zipf(1.2, rng.integers(5, 31)) - 1, V - 1)) + [END]
    chunks.append(c[:args.chunk_len])
tok = np.concatenate([np.asarray(c, dtype=np.int64) for c in chunks])
offsets = np.r_[0, np.cumsum([len(c) for c in chunks])].astype(np.int64)
reset = END if args.mode == "native" else None
cur = qlm.attn_queries(tok, offsets, START, reset)
nb = len(edges) + 1
NP = Q1 * Q1 + nb + nb * Q1
p = 0.5 * rng.standard_normal(NP)
g = np.ascontiguousarray(rng.standard_normal((len(tok), D)) / len(tok))
out = {"mode": args.mode, "chunks": args.chunks, "chunk_len": args.chunk_len, "V": V, "d": D, "edges": edges,
       "end_start_resets": reset is not None, "positions": int(len(tok)), "threads": os.cpu_count(),
       "load_average_start": os.getloadavg(), "rss_after_data_GB": rss()}


def best(f):
    ts, r = [], None
    for _ in range(args.reps):
        t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
    return min(ts), r


if args.mode in ("native", "parity"):
    A = qlm.AttentionStep(EMB, EQ, tok, offsets, cur, edges)
    out["pairs"] = int(A.pairs)
    t_x, X = best(lambda: A.states(p))
    t_g, gr = best(lambda: A.grad(p, g))
    out["native"] = {"states_s": t_x, "grad_s": t_g, "states_plus_grad_s": t_x + t_g,
                     "deterministic_repeat": bool(np.array_equal(gr, A.grad(p, g))), "rss_peak_GB": rss(),
                     "ns_per_pair_states_plus_grad": (t_x + t_g) / A.pairs * 1e9}

if args.mode in ("numpy", "parity"):
    assert edges == (1, 3, 7)
    src = open(os.path.join(QLM_DIR, "v6/lcurve.py")).read()
    want = {"pairs", "split", "attend", "states", "attn_grad"}
    defs = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want]
    band = lambda dist: 0 if dist <= 1 else 1 if dist <= 3 else 2 if dist <= 7 else 3
    G = dict(np=np, EMB=EMB, EQ=EQ, START=START, D=D, Q1=Q1, band=band)
    exec(compile(ast.Module(body=defs, type_ignores=[]), "lcurve.py (definitions)", "exec"), G)
    t = time.perf_counter(); dd = G["pairs"](chunks); t_p = time.perf_counter() - t
    out["pairs"] = int(len(dd["pos"]))
    gs = g * dd["n"]
    t_a, (al, r) = best(lambda: G["attend"](dd, *G["split"](p)))
    t_g2, gr2 = best(lambda: G["attn_grad"](dd, al, g))
    out["numpy"] = {"pairs_build_s": t_p, "attend_s": t_a, "attn_grad_s": t_g2, "attend_plus_grad_s": t_a + t_g2,
                    "rss_peak_GB": rss(), "ns_per_pair_attend_plus_grad": (t_a + t_g2) / len(dd["pos"]) * 1e9}
    if args.mode == "parity":
        Xr = np.hstack([EMB[dd["cur"]], r])
        out["parity"] = {"states_max_rel_diff": float(np.abs(X - Xr).max() / np.abs(Xr).max()),
                         "grad_max_rel_diff": float(np.abs(gr - gr2).max() / np.abs(gr2).max())}
out["load_average_end"] = os.getloadavg()
print(json.dumps(out, indent=1))
if args.out:
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
