"""The embedding-native block: engine against the Python reference, on TinyStories at 10k.

Measures the operations the experiments repeat, at their real sizes:
- evaluation of the decision partition (dev 3000-4999): reference `t2r1.evaluate`, engine
  `BlockModel.evaluate` (parallel over sentences);
- T2's same-slot measurement on fit sentences: reference `t2r1.measure`, engine
  `BlockModel.slot_sweep` (the raw counterfactuals; centring and refits stay in Python);
- the readout objective and gradient on every training position: reference fblock's `nll`,
  engine `qlm.learn.linear_nll_grad`.

The block is fitted with a small readout (--ml-sents 300): speed does not depend on the
readout's quality. Results (with the machine's load average) are written as JSON to
bench/results/.

    QLM_RESEARCH=../esoteric/q-lm .venv/bin/python python/bench/bench_block.py [--arm F1|F3] [--fit-sents 500]
"""
import argparse, json, os, platform, sys, tempfile, time

import numpy as np
import qlm

R = os.path.abspath(os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(R, "v6"))
sys.path.insert(0, os.path.join(R, "v2"))
import ckpt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="F3")
ap.add_argument("--fit-sents", type=int, default=500)
ap.add_argument("--ml-sents", default="300")
args = ap.parse_args()
load0 = os.getloadavg()

here = os.path.join(R, "v6")
src = open(os.path.join(here, "t2r1.py")).read()
src = src[: src.index("\nM, bb = M0.copy(), bb0.copy()")]
os.chdir(R)
sys.argv = [os.path.join(here, "t2r1.py"), "data/ts", "10000", "--embed", "data/ts/embed-10000-svd-32.npz", "--arm", args.arm,
            "--ml-sents", args.ml_sents, "--fit-sents", str(args.fit_sents)]
T = {"__name__": "t2r1_bench", "__file__": os.path.join(here, "t2r1.py")}
exec(compile(src, "t2r1.py", "exec"), T)
G = T["G"]
out = os.path.join(tempfile.mkdtemp(prefix="qlm-bench-block-"), "ck")
ckpt.from_fblock(G, out, sys.argv[1:], here)
m = qlm.block.BlockModel(out)
wid, dev, END, enc = G["wid"], G["dev"], G["END"], G["enc"]
res = {"arm": args.arm, "checkpoint_id": m.id, "threads": os.cpu_count(), "machine": platform.machine(), "load_average_start": load0}


def timed(f):
    a = time.time()
    v = f()
    return v, time.time() - a


# evaluation of the decision partition
seqs = [[wid[w] for w in dev[i]] + [END] for i in range(3000, 5000)]
b_ref, t_ref = timed(lambda: T["evaluate"](3000, 5000, T["M0"], T["bb0"]))
e, t_e = timed(lambda: m.evaluate(seqs))
res["evaluate_dev_3000_4999"] = {"sentences": len(seqs), "reference_s": t_ref, "engine_s": t_e, "speedup": t_ref / t_e,
                                 "bits_reference": b_ref, "bits_engine": e["bits"]}
print(json.dumps(res["evaluate_dev_3000_4999"]), flush=True)

# T2's same-slot measurement
fit = [list(s) + [END] for s in enc[: args.fit_sents] if len(s) + 1 >= 3]
(_, _, wts, _), t_ref = timed(lambda: T["measure"](T["M0"], T["bb0"]))
sw, t_e = timed(lambda: m.slot_sweep(fit))
# the reference skips slots whose only candidate is the occupant (uninformative once centred);
# the sweep reports them, so it holds one row more per such slot
res["same_slot_measurement"] = {"note": "the engine also reports slots whose only candidate is the occupant", "fit_sentences": args.fit_sents, "comparisons_reference": int(wts.sum()), "comparisons_engine": int(len(sw["node"])),
                                "reference_s": t_ref, "engine_s": t_e, "speedup": t_ref / t_e}
print(json.dumps(res["same_slot_measurement"]), flush=True)

# the readout objective and gradient on every training position
X = np.vstack([G["states_batch"](np.array(list(s) + [END])) for s in enc])
Y = np.concatenate([np.array(list(s) + [END]) for s in enc])
W = np.ascontiguousarray(G["W_ml"])
G["Xm"], G["Ym"] = X, Y
(f_ref, _), t_ref = timed(lambda: G["nll"](W.ravel()))
(f_e, _), t_e = timed(lambda: qlm.learn.linear_nll_grad(X, Y.astype(np.int64), W))
res["readout_nll_grad"] = {"positions": int(len(Y)), "width": int(X.shape[1]), "classes": int(W.shape[1]), "reference_s": t_ref, "engine_s": t_e,
                           "speedup": t_ref / t_e, "relative_difference": abs(f_e - f_ref) / abs(f_ref)}
print(json.dumps(res["readout_nll_grad"]), flush=True)
res["load_average_end"] = os.getloadavg()
od = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench", "results")
os.makedirs(od, exist_ok=True)
p = os.path.join(od, f"block-{args.arm}-{time.strftime('%Y%m%dT%H%M%S')}.json")
with open(p, "w") as f:
    json.dump(res, f, indent=1)
print("written", p)
