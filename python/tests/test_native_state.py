"""The engine's execution state, as Python reads it, against independent computations.

Python should ask the engine for its state rather than rebuild it. This checks what the bindings
return on a real role-block checkpoint (default: the 100k FR, occurrence H1 + attended K4):
- role_inputs: the occurrence block's input is the HMM forward posterior of q-lm v5/hmm.py (the
  parity reference, numpy) to 1e-12; the attended block's is the role table read through the
  route `run` reports;
- role_features: (u P - mu) * scl of those inputs, and the states' last columns;
- roles(): the arrays the checkpoint stores;
- Session: every pushed token's log-probability and every next-position logit row equal
  full-sentence execution (bit for bit); role_state() is the occurrence input; a seeded sample
  equals inverse-CDF sampling of next_log_probs;
- linear_logits / linear_log_probs on the states give `run`'s logits and log-probabilities;
- AttentionStep.weights: each position's weights sum to 1 and Σ α EMB[k] is the read;
- error cases: out-of-range tokens, u outside [0, 1), explicit policies, bad shapes.

    QLM_RESEARCH=../esoteric/q-lm python python/tests/test_native_state.py [--ckpt DIR] [--sents 60]
"""
import argparse, os, sys

import numpy as np
import qlm

R = os.path.abspath(os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(R, "v5"))
import hmm as ref  # noqa: E402  (v5/hmm.py: the HMM parity reference)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(R, "ckpt", "ctx100k-ro30000-H1@3+K4@3-coopFR"))
ap.add_argument("--sents", type=int, default=60)
args = ap.parse_args()
TOL = 1e-12
fails = []


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b)))) if a.size else 0.0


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


m = qlm.BlockModel(args.ckpt)
vocab = [l.rstrip("\n") for l in open(os.path.join(args.ckpt, "vocab.txt"))][: m.v]
wid = {w: i for i, w in enumerate(vocab)}
END = m.v
seqs = []
for line in open(os.path.join(R, "data", "ts", "dev.txt")).readlines()[1000:]:
    ws = line.split()
    if ws and all(w in wid for w in ws):
        seqs.append([wid[w] for w in ws] + [END])
    if len(seqs) == args.sents:
        break
roles = m.roles()
kinds = [r["kind"] for r in roles]
print(f"checkpoint {m.id[:12]} ({os.path.basename(args.ckpt)}): roles {kinds}, {len(seqs)} sentences, engine {qlm.ENGINE_REVISION[:12]}")
assert roles, "this test needs a checkpoint with role blocks"

# --- roles(): the stored arrays -----------------------------------------------------------------
check(all(r["p"].shape == (r["states"], r["dim"]) and r["mu"].shape == (r["dim"],) for r in roles), "roles(): P is K x dim, mu is dim")
widths = [r["dim"] for r in roles]

worst = dict(occ=0.0, att=0.0, proj=0.0, cols=0.0, lp=0.0, logits=0.0)
exact = dict(session_lp=True, session_logits=True, role_state=True, sample=True)
rng = np.random.default_rng(0)
for s in seqs:
    n = len(s)
    run = m.run(s)
    u = m.role_inputs(s)
    g = m.role_features(s)
    x = run["states"]
    # role columns are the states' last columns, and the projection of the inputs
    worst["cols"] = max(worst["cols"], rel(g, x[:, x.shape[1] - sum(widths):]))
    at = 0
    for b, r in enumerate(roles):
        k = r["states"]
        assert u[b].shape == (n, k)
        proj = (u[b] @ r["p"] - r["mu"]) * r["scl"]
        worst["proj"] = max(worst["proj"], rel(g[:, at:at + r["dim"]], proj))
        at += r["dim"]
        if r["kind"] == "occurrence":
            H = ref.HMM(r["pi"], r["a"], r["e"], None)
            post, _ = H.forward(s[: n - 1])
            want = np.vstack([np.zeros(k)] + post) if n > 1 else np.zeros((1, k))
            worst["occ"] = max(worst["occ"], rel(u[b], want))
        elif r["kind"] == "attended":
            T = r["table"]
            want = np.zeros((n, k))
            for t, route in enumerate(run["routes"]):
                for node, wt in route:
                    want[t] += wt * T[(m.v + 1) if node < 0 else s[node]]
            worst["att"] = max(worst["att"], rel(u[b], want))
    # the readout's forward map on the engine's states
    W = m.readout()
    worst["logits"] = max(worst["logits"], rel(qlm.linear_logits(x, W), run["logits"]))
    lp = qlm.linear_log_probs(x, W)
    worst["lp"] = max(worst["lp"], rel(lp[np.arange(n), s], run["logp"]))
    # an incremental session reproduces the full run
    ses = m.session()
    for t, tok in enumerate(s):
        z, _ = ses.next_logits()
        exact["session_logits"] &= bool(np.array_equal(z, run["logits"][t]))
        st = ses.role_state()
        for b, r in enumerate(roles):
            if r["kind"] == "occurrence":
                exact["role_state"] &= bool(np.array_equal(st[b], u[b][t]))
            else:
                exact["role_state"] &= st[b].size == 0
        if t < n - 1:
            uu = float(rng.random())
            lpn = ses.next_log_probs()
            want = min(int(np.searchsorted(np.cumsum(np.exp(lpn)), uu, side="right")), len(lpn) - 1)
            exact["sample"] &= ses.sample(uu) == want
        exact["session_lp"] &= ses.push(tok) == run["logp"][t]
    exact["session_lp"] &= ses.tokens == s and ses.unscored == 0 and abs(ses.total_logp - float(np.sum(run["logp"]))) < 1e-9

check(worst["occ"] <= TOL, f"occurrence role inputs = v5/hmm.py forward posteriors (worst {worst['occ']:.1e})")
if "attended" in kinds:
    check(worst["att"] <= TOL, f"attended role inputs = table read through run's routes (worst {worst['att']:.1e})")
check(worst["proj"] <= TOL, f"role_features = (u P - mu) * scl (worst {worst['proj']:.1e})")
check(worst["cols"] == 0.0, "role_features are the states' last columns (identical)")
check(worst["logits"] == 0.0, "linear_logits(states, W) = run's logits (identical)")
check(worst["lp"] <= TOL, f"linear_log_probs(states, W)[y] = run's logp (worst {worst['lp']:.1e})")
check(exact["session_logits"], "Session.next_logits = run's logits at every position (identical)")
check(exact["session_lp"], "Session.push log-probabilities = run's logp (identical); total_logp, tokens")
check(exact["role_state"], "Session.role_state = the occurrence input of the next position (identical)")
check(exact["sample"], "Session.sample(u) = inverse-CDF sampling of next_log_probs")

# --- attention weights: the kernel the reads use -------------------------------------------------
V, d, dq = 50, 6, 4
emb = rng.standard_normal((V + 2, d))
emb[V] = 0.0
h = emb[:, :dq] / np.maximum(np.linalg.norm(emb[:, :dq], axis=1, keepdims=True), 1e-12)
eq = np.hstack([h, np.ones((V + 2, 1))])
lens = [1, 3, 9, 14, 2, 22]
tok = np.concatenate([np.append(rng.integers(0, V, size=l - 1), V) for l in lens]).astype(np.int64)
offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
cur = qlm.attn_queries(tok, offsets, V + 1)
st = qlm.AttentionStep(emb, eq, tok, offsets, cur)
p = rng.standard_normal(st.n_params)
al, starts = st.weights(p)
check(len(al) == st.pairs and len(starts) == st.n + 1 and starts[-1] == len(al), "AttentionStep.weights: one weight per pair, n + 1 offsets")
rd = st.read(p)
worst_r, sums = 0.0, True
for si in range(len(lens)):
    o = offsets[si]
    for t in range(lens[si]):
        a, b = int(starts[o + t]), int(starts[o + t + 1])
        assert b - a == max(t - 1, 0)
        sums &= (a == b) or abs(al[a:b].sum() - 1.0) < 1e-12
        r = al[a:b] @ emb[tok[o:o + (b - a)]] if b > a else np.zeros(d)
        worst_r = max(worst_r, rel(r, rd[o + t]))
check(sums, "AttentionStep.weights: each position's weights sum to 1")
check(worst_r <= TOL, f"AttentionStep.weights: Σ α EMB[k] = read (worst {worst_r:.1e})")

# --- refusals ---------------------------------------------------------------------------------
ses = m.session()
raises(lambda: ses.push(m.v + 1), "Session.push refuses a token out of range")
raises(lambda: ses.push_unscored(m.v + 5), "Session.push_unscored refuses a token out of range")
raises(lambda: ses.sample(1.0), "Session.sample refuses u = 1")
raises(lambda: m.session(("explicit", [[]])), "BlockModel.session refuses explicit routes")
raises(lambda: m.role_inputs([m.v + 1]), "role_inputs refuses a token out of range")
raises(lambda: qlm.linear_logits(np.zeros((2, 3)), np.zeros((3, 4))), "linear_logits refuses mismatched shapes")
raises(lambda: qlm.linear_log_probs(np.zeros((2, 3)), np.zeros((4, 0))), "linear_log_probs refuses V = 0")
check(qlm.linear_logits(np.zeros((0, 3)), np.ones((4, 5))).shape == (0, 5), "linear_logits: no rows gives an empty result")

print("NATIVE STATE OK" if not fails else f"NATIVE STATE FAIL: {fails}")
sys.exit(1 if fails else 0)
