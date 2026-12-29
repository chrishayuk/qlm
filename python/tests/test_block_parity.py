"""Parity: the native embedding-native block (qlm.block.BlockModel) against the Python reference.

The reference is the research repo's own code: v6/t2r1.py's definitions (which execute
v6/fblock.py to fit the block), so routes, states, memory activations, logits, matched-slot
routes and same-slot counterfactuals are compared with the functions the experiments use.
Tolerance: 1e-12 relative. For values that pass through the memory (F2/F3) the reference's
own error is measured (its |u|^2 - 2 u.k + |k|^2 distances, whose cancellation 1 / tau amplifies,
against an exact (u - k)^2 evaluation), and those values may differ by max(1e-12, 10x that floor).
Discrete decisions (routes, memory keys, candidate sets) must be identical.

The block is fitted with a small readout (--ml-sents 300) for speed: parity does not need a
good model. The fitted block is saved with v6/ckpt.py and loaded by the engine, which also
checks the checkpoint format end to end.

    QLM_RESEARCH=../esoteric/q-lm .venv/bin/python python/tests/test_block_parity.py [--arm F1|F3|both] [--sents 150]
"""
import argparse, json, math, os, shutil, sys, tempfile, time

import numpy as np
import qlm

R = os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm")
R = os.path.abspath(R)
sys.path.insert(0, os.path.join(R, "v6"))
sys.path.insert(0, os.path.join(R, "v2"))
import ckpt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="both")
ap.add_argument("--sents", type=int, default=150)
ap.add_argument("--ml-sents", default="300")
args = ap.parse_args()
TOL = 1e-12


def reference(arm):
    """t2r1.py's namespace up to its first cycle (the fitted block and its functions)."""
    here = os.path.join(R, "v6")
    src = open(os.path.join(here, "t2r1.py")).read()
    src = src[: src.index("\nM, bb = M0.copy(), bb0.copy()")]
    old = os.getcwd()
    os.chdir(R)
    sys.argv = [os.path.join(here, "t2r1.py"), "data/ts", "10000", "--embed", "data/ts/embed-10000-svd-32.npz", "--arm", arm, "--ml-sents", args.ml_sents]
    T = {"__name__": "t2r1_ref", "__file__": os.path.join(here, "t2r1.py")}
    try:
        exec(compile(src, "t2r1.py", "exec"), T)
    finally:
        os.chdir(old)
    return T


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b)))) if a.size else 0.0


def check(arm, report):
    t0 = time.time()
    T = reference(arm)
    G = T["G"]
    fit_s = time.time() - t0
    tmp = tempfile.mkdtemp(prefix="qlm-block-parity-")
    out = os.path.join(tmp, f"fblock-{arm}")
    old = os.getcwd()
    os.chdir(R)
    try:
        cid = ckpt.from_fblock(G, out, sys.argv[1:], os.path.join(R, "v6"))
    finally:
        os.chdir(old)
    man, arrays, vocab = ckpt.load(out)
    assert man["checkpoint_id"] == cid and vocab == list(G["inv"][i] for i in range(G["V"]))
    assert qlm.block.checkpoint_manifest(out)["checkpoint_id"] == cid
    m = qlm.block.BlockModel(out)
    ms = qlm.block.BlockModel(out, sparse=True)
    assert m.id == cid and m.arm == arm and m.width == G["D"]

    wid, dev, END = G["wid"], G["dev"], G["END"]
    seqs = [[wid[w] for w in dev[i]] + [END] for i in range(1000, 1000 + args.sents)]
    W = G["W_ml"]
    worst = dict(route_weight=0.0, state=0.0, memory_weight=0.0, logits=0.0, logp=0.0, sparse_logp=0.0, matched_logp=0.0, slot_logp=0.0, replay=0.0)
    mism = dict(routes=0, memory_keys=0, matched_routes=0, slot_candidates=0)
    rng = np.random.default_rng(0)
    M2 = T["M0"] + 0.5 * rng.standard_normal(T["M0"].shape) * np.abs(T["M0"]).mean()
    bb2 = T["bb0"][::-1].copy()
    n_slot = 0
    tp = te = 0.0
    for si, s in enumerate(seqs):
        seq = np.array(s)
        a = time.time()
        X = G["states_batch"](seq)
        r_ref = G["reads_batch"](seq)
        sel_ref, _, cur = T["routes"](seq, T["M0"], T["bb0"])
        lp_ref = T["lsm"](X @ W[:-1] + W[-1])
        tp += time.time() - a
        a = time.time()
        o = m.run(s)
        te += time.time() - a
        # routes: the same nodes in the same order, weights to tolerance
        for t, (re_, rr) in enumerate(zip(o["routes"], sel_ref)):
            if [j for j, _ in re_] != [j for j, _ in rr]:
                mism["routes"] += 1
            else:
                worst["route_weight"] = max(worst["route_weight"], rel([w for _, w in re_], [w for _, w in rr]))
        worst["state"] = max(worst["state"], rel(o["states"], X))
        if arm in ("F1", "F3"):
            worst["state"] = max(worst["state"], rel(o["states"][:, G["d"]:2 * G["d"]], r_ref))
        worst["logits"] = max(worst["logits"], rel(o["logits"], X @ W[:-1] + W[-1]))
        worst["logp"] = max(worst["logp"], rel(o["logp"], lp_ref[np.arange(len(s)), seq]))
        worst["sparse_logp"] = max(worst["sparse_logp"], rel(ms.run(s)["logp"], o["logp"]))
        if G["USE_FFN"]:  # memory activations: the reference's nearest keys and weights
            d = G["d"]
            u = X[:, : 2 * d] if G["USE_ATT"] else X[:, :d]
            keys = G["keys"]
            dd = (u ** 2).sum(1)[:, None] - 2 * u @ keys.T + (keys ** 2).sum(1)[None, :]
            nn = np.argsort(dd, 1)[:, : G["SOFT"]]
            wr = np.exp(-(np.take_along_axis(dd, nn, 1) - np.take_along_axis(dd, nn, 1)[:, :1]) / G["tau"])
            wr /= wr.sum(1, keepdims=True)
            for t in range(len(s)):
                if list(nn[t]) != o["memory_keys"][t]:
                    mism["memory_keys"] += 1
                else:
                    worst["memory_weight"] = max(worst["memory_weight"], rel(o["memory_weights"][t], wr[t]))
        # matched slots under another relevance
        sel2, _, _ = T["routes"](seq, M2, bb2)
        r2 = T["read"](seq, sel2)
        lp2 = T["lsm"](T["zlog"](T["Ein"][cur], r2))[np.arange(len(s)), seq]
        o2 = m.run(s, ("matched", M2, bb2))
        mism["matched_routes"] += sum(1 for a_, b_ in zip(o2["routes"], sel2) if [j for j, _ in a_] != [j for j, _ in b_])
        worst["matched_logp"] = max(worst["matched_logp"], rel(o2["logp"], lp2))
        # same-slot counterfactuals (t2r1's measurement), on a subset
        if si < 40:
            sw = m.slot_sweep([s])
            k = 0
            r = T["read"](seq, sel_ref)
            ce = T["Ein"][cur]
            for t in range(2, len(s)):
                occ = [j for j, _ in sel_ref[t]]
                for sl, (o_, al) in enumerate(sel_ref[t]):
                    cand = np.array([j for j in range(t - 1) if j == o_ or j not in occ])
                    R2 = r[t][None, :] + al * (T["Ein"][seq[cand]] - T["Ein"][seq[o_]][None, :])
                    u_ = T["lsm"](T["zlog"](np.repeat(ce[t][None, :], len(R2), 0), R2))[:, seq[t]]
                    nodes = sw["node"][k:k + len(cand)]
                    if list(nodes) != list(cand) or not np.all(sw["pos"][k:k + len(cand)] == t):
                        mism["slot_candidates"] += 1
                    else:
                        worst["slot_logp"] = max(worst["slot_logp"], rel(sw["logp"][k:k + len(cand)], u_))
                    k += len(cand)
                    n_slot += len(cand)
            assert k == len(sw["node"]), "the sweep holds exactly the reference's candidates"
            # replay: one substitution against an explicit Python re-run
            ts = [t for t in range(2, len(s)) if sel_ref[t] and len(sel_ref[t]) < t - 1]
            if ts:
                t = ts[-1]
                j = next(j for j in range(t - 1) if j not in [x for x, _ in sel_ref[t]])
                rp = m.replay(s, [("slot", t, 0, j)])
                sel3 = [list(x) for x in sel_ref]
                sel3[t][0] = (j, sel3[t][0][1])
                lp3 = T["lsm"](T["zlog"](ce, T["read"](seq, sel3)))[np.arange(len(s)), seq]
                worst["replay"] = max(worst["replay"], rel(rp["logp"], lp3))
                assert rp["positions"] == [t] and rp["recomputed"]["read"] == 1
    # the reference's own floor for memory-dependent values: its |u|^2 - 2 u.k + |k|^2 distances
    # against an exact (u - k)^2 evaluation (cancellation amplified by 1 / tau)
    floor = 0.0
    if G["USE_FFN"]:
        d = G["d"]
        keys, vals, tau, SOFT = G["keys"], G["vals"], G["tau"], G["SOFT"]
        for s in seqs[:50]:
            X = G["states_batch"](np.array(s))
            u = X[:, : 2 * d] if G["USE_ATT"] else X[:, :d]
            de = ((u[:, None, :] - keys[None, :, :]) ** 2).sum(-1)
            nn = np.argsort(de, 1)[:, :SOFT]
            we = np.exp(-(np.take_along_axis(de, nn, 1) - np.take_along_axis(de, nn, 1)[:, :1]) / tau)
            we /= we.sum(1, keepdims=True)
            fe = np.einsum("ik,ikd->id", we, vals[nn])
            Xe = X.copy()
            Xe[:, -d:] = fe
            floor = max(floor, rel(Xe @ W[:-1] + W[-1], X @ W[:-1] + W[-1]))
    # evaluation statistics
    ev = m.evaluate(seqs)
    ref_nats = 0.0
    for s in seqs:
        X = G["states_batch"](np.array(s))
        ref_nats -= T["lsm"](X @ W[:-1] + W[-1])[np.arange(len(s)), s].sum()
    worst["evaluate_nats"] = abs(ev["nats"] - ref_nats) / ref_nats
    # the readout objective and gradient, against fblock's own nll on these positions
    Xs = np.vstack([G["states_batch"](np.array(s)) for s in seqs])
    Ys = np.concatenate([np.array(s) for s in seqs])
    G["Xm"], G["Ym"] = Xs, Ys
    a = time.time()
    f_ref, g_ref = G["nll"](W.ravel())
    t_ref = time.time() - a
    a = time.time()
    f_e, g_e = qlm.learn.linear_nll_grad(Xs, Ys.astype(np.int64), np.ascontiguousarray(W))
    t_e = time.time() - a
    worst["nll"] = abs(f_e - f_ref) / abs(f_ref)
    worst["nll_grad"] = float(np.max(np.abs(g_e.ravel() - g_ref)) / max(1e-300, np.max(np.abs(g_ref))))
    shutil.rmtree(tmp, ignore_errors=True)
    mem_dep = {"state", "memory_weight", "logits", "logp", "matched_logp", "slot_logp", "replay"} if G["USE_FFN"] else set()
    tol = {k: (max(TOL, 10 * floor) if k in mem_dep else TOL) for k in worst}
    ok = all(v == 0 for v in mism.values()) and all(worst[k] <= tol[k] for k in worst)
    res = {"arm": arm, "checkpoint_id": cid, "sentences": len(seqs), "slot_candidates_checked": n_slot, "worst_relative": worst, "mismatches": mism,
           "seconds": {"reference_fit": round(fit_s, 1), "per_sentence_run_reference": tp / len(seqs), "per_sentence_run_engine": te / len(seqs),
                       "nll_grad_reference": t_ref, "nll_grad_engine": t_e},
           "reference_floor_memory_logits": floor, "tolerance": tol, "pass": ok}
    report.append(res)
    print(json.dumps(res, indent=1), flush=True)
    return ok


arms = ["F1", "F3"] if args.arm == "both" else [args.arm]
rep = []
oks = [check(a, rep) for a in arms]
print("BLOCK PARITY", "PASS" if all(oks) else "FAIL")
sys.exit(0 if all(oks) else 1)
