"""The story read through the Python bindings (qlm.StoryRead, qlm.StoryCandidates,
BlockModel.with_story_read, BlockModel.first_pass_states) on a real sentence block with random
read parameters, against a numpy transcription of q-lm v6/bnd001.py / bnd002.py (PREV, PQC):
- first-pass states are the state's read and role columns (a single-read model);
- the corpus kernel's reads equal softmax((s1 Q) . (e(w) K)) over the last `window` sentences'
  words times VP, per story; a story's first sentence reads nothing;
- the credit of the value table, Q and K equals finite differences of a linear loss of the reads;
- a story session's logits equal the numpy readout of the state plus the read (and the
  interaction block, when one is set); score_stories equals the session's pushes;
- a distance-aware read (value maps M, distance preference U and beta; q-lm v6/hist.py) equals its
  numpy transcription: reads, credit of every part, story-session logits; zero parts change nothing;
- refusals.
The fitted research artifacts are checked in q-lm (tools/story_read_parity.py).

    QLM_RESEARCH=../esoteric/q-lm python python/tests/test_story_read.py [--ckpt DIR]
"""
import argparse, os, sys

import numpy as np
import qlm

R = os.path.abspath(os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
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


rng = np.random.default_rng(5)
m = qlm.BlockModel(args.ckpt)
V, d = m.v, m.d
END = V
E = np.asarray(m.value_table())  # this checkpoint reads the embedding itself
W = np.asarray(m.readout())
din, RANK, WIN = m.width - 2 * d + d, 4, 2
stories = [[[int(t) for t in rng.integers(0, V, size=int(n))] + [END] for n in rng.integers(2, 9, size=int(k))] for k in (4, 1, 3, 5)]
seqs = [s for st in stories for s in st]
sid = [i for i, st in enumerate(stories) for _ in st]
X, y = m.states(seqs)
X = np.asarray(X)
first = np.asarray(m.first_pass_states(seqs))
check(first.shape == (len(X), din) and float(np.abs(first - X[:, d:]).max()) == 0.0, "first-pass states are the state's read and role columns")
VP = 0.3 * rng.standard_normal((V + 2, d))
Q, K = 0.5 * rng.standard_normal((din, RANK)), 0.5 * rng.standard_normal((d, RANK))


def reads_np(VP, Q, K, win=WIN):
    out, o = np.zeros((len(X), d)), 0
    for i, s in enumerate(seqs):
        toks = [w for j in range(max(0, i - win), i) if sid[j] == sid[i] for w in seqs[j] if w < END]
        if toks:
            sc = (first[o:o + len(s)] @ Q) @ (E[toks] @ K).T
            b = np.exp(sc - sc.max(1, keepdims=True))
            b /= b.sum(1, keepdims=True)
            out[o:o + len(s)] = b @ VP[toks]
        o += len(s)
    return out


read = qlm.StoryRead(VP, Q, K, WIN)
cands = qlm.StoryCandidates(seqs, sid, WIN, END)
check((cands.positions, cands.sentences) == (len(X), len(seqs)), "candidates cover the corpus")
r = np.asarray(read.reads(m, first, cands))
ref = reads_np(VP, Q, K)
check(float(np.abs(r - ref).max()) < 1e-12, f"reads equal the numpy transcription (worst {np.abs(r - ref).max():.1e})")
check(float(np.abs(r[:len(stories[0][0])]).max()) == 0.0 and float(np.abs(ref).max()) > 0.0, "a story's first sentence reads nothing; later ones do")
uni = np.asarray(qlm.StoryRead(VP, np.zeros_like(Q), np.zeros_like(K), 1).reads(m, first, qlm.StoryCandidates(seqs, sid, 1, END)))
prev = [w for w in stories[0][0] if w < END]
n0 = len(stories[0][0])
check(float(np.abs(uni[n0] - VP[prev].mean(0)).max()) < 1e-12, "zero addressing reads the previous sentence uniformly (PREV)")

C = rng.standard_normal(ref.shape)
g = read.grads(m, first, cands, C)
worst = 0.0
for name, P0 in (("values", VP), ("q", Q), ("k", K)):
    ana = np.asarray(g[name])
    idx = np.argsort(-np.abs(ana).ravel())[:6]
    for i in idx:
        e = np.zeros(P0.size)
        e[i] = 1e-5
        e = e.reshape(P0.shape)
        args_p = {"values": (VP, Q, K), "q": (VP, Q, K), "k": (VP, Q, K)}[name]
        hi = [a + e if a is P0 else a for a in args_p]
        lo = [a - e if a is P0 else a for a in args_p]
        num = float(((reads_np(*hi) - reads_np(*lo)) * C).sum() / 2e-5)
        worst = max(worst, abs(num - ana.ravel()[i]) / (abs(num) + 1e-12))
check(worst < 1e-6, f"credit equals finite differences of a linear loss (worst relative {worst:.1e})")

Pm, Rm, Om = (0.05 * rng.standard_normal(s) for s in ((m.width, 8), (m.width, 8), (8, 2 * d)))
mu, sd = X.mean(0), X.std(0) + 1e-8
blk = qlm.Interaction(Pm, Rm, Om, mu, sd)
for tag, mm, use in (("story read", m.with_story_read(read), None), ("story read + interaction block", m.with_story_read(read).with_interaction(blk), blk)):
    Xs = X.copy()
    Xs[:, d:2 * d] += ref
    if use is not None:
        Xs[:, :2 * d] += np.asarray(use.outputs(np.ascontiguousarray(Xs)))
    worst, wstate, o = 0.0, 0.0, 0
    for st in stories:
        ses = mm.story_session(1000)
        lps = []
        for s in st:
            for t, tok in enumerate(s):
                worst = max(worst, float(np.abs(np.asarray(ses.base_logits()) - (Xs[o + t] @ W[:-1] + W[-1])).max()))
                wstate = max(wstate, float(np.abs(np.asarray(ses.readout_input()) - Xs[o + t]).max()))
                lps.append(ses.push(tok))
            o += len(s)
        full = np.asarray(mm.score_stories([st], 1000)[0])
        check(bool((full == np.asarray(lps)).all()), f"{tag}: score_stories equals the session's pushes ({len(lps)} tokens)")
    check(worst < 1e-10, f"{tag}: story-session logits equal the numpy readout of the state (worst {worst:.1e})")
    check(wstate < 1e-10, f"{tag}: story-session readout_input() equals the frame's readout input (worst {wstate:.1e})")
check(float(np.abs(np.asarray(m.with_story_read(read).states(seqs)[0]) - X).max()) == 0.0, "sentences on their own are unchanged by a story read")

# the distance-aware read: r += sum_d (sum_{j at d} b_j VP[w_j]) (I + M_d), scores + s1.U[:, d] + beta[d]
W3 = 3
M3, U3, B3 = 0.3 * rng.standard_normal((W3, d, d)), 0.4 * rng.standard_normal((din, W3)), rng.standard_normal(W3)


def reads_dist(VP, Q, K, M, U, beta):
    out, o = np.zeros((len(X), d)), 0
    for i, s in enumerate(seqs):
        back = [(w, i - j - 1) for j in range(max(0, i - W3), i) if sid[j] == sid[i] for w in seqs[j] if w < END]
        if back:
            toks, dist = np.array([w for w, _ in back]), np.array([x for _, x in back])
            s1 = first[o:o + len(s)]
            sc = (s1 @ Q) @ (E[toks] @ K).T + (s1 @ U)[:, dist] + beta[dist]
            b = np.exp(sc - sc.max(1, keepdims=True))
            b /= b.sum(1, keepdims=True)
            for k in range(W3):
                v = b[:, dist == k] @ VP[toks[dist == k]]
                out[o:o + len(s)] += v + v @ M[k]
        o += len(s)
    return out


P3 = {"values": VP, "q": Q, "k": K, "value_maps": M3, "query_bias": U3, "bias": B3}
rd = qlm.StoryRead(VP, Q, K, W3, value_maps=M3, query_bias=U3, bias=B3)
c3 = qlm.StoryCandidates(seqs, sid, W3, END)
ref3 = reads_dist(*P3.values())
r3 = np.asarray(rd.reads(m, first, c3))
check(rd.distance_aware and not read.distance_aware and float(np.abs(r3 - ref3).max()) < 1e-12, f"distance-aware reads equal the numpy transcription (worst {np.abs(r3 - ref3).max():.1e})")
zero = qlm.StoryRead(VP, Q, K, W3, bias=np.zeros(W3))
plain = np.asarray(qlm.StoryRead(VP, Q, K, W3).reads(m, first, c3))
check(zero.distance_aware and bool((np.asarray(zero.reads(m, first, c3)) == plain).all()) and float(np.abs(r3 - plain).max()) > 1e-3, "zero distance parts change nothing; fitted ones do")
g3 = rd.grads(m, first, c3, C)
worst = 0.0
for name, P0 in P3.items():
    ana = np.asarray(g3[name])
    check(ana.shape == P0.shape, f"distance-aware credit of {name} has its shape {P0.shape}")
    for i in np.argsort(-np.abs(ana).ravel())[:5]:
        e = np.zeros(P0.size)
        e[i] = 1e-5
        e = e.reshape(P0.shape)
        num = float(((reads_dist(*[a + e if k == name else a for k, a in P3.items()]) - reads_dist(*[a - e if k == name else a for k, a in P3.items()])) * C).sum() / 2e-5)
        worst = max(worst, abs(num - ana.ravel()[i]) / (abs(num) + 1e-12))
check(worst < 1e-6, f"distance-aware credit (values, q, k, value_maps, query_bias, bias) equals finite differences (worst relative {worst:.1e})")
check("value_maps" not in g, "a read without distance parts reports no distance credit")
md = m.with_story_read(rd).with_interaction(blk)
Xs = X.copy()
Xs[:, d:2 * d] += ref3
Xs[:, :2 * d] += np.asarray(blk.outputs(np.ascontiguousarray(Xs)))
worst, wstate, o = 0.0, 0.0, 0
for st in stories:
    ses = md.story_session(1000)
    for s in st:
        for t, tok in enumerate(s):
            worst = max(worst, float(np.abs(np.asarray(ses.base_logits()) - (Xs[o + t] @ W[:-1] + W[-1])).max()))
            wstate = max(wstate, float(np.abs(np.asarray(ses.readout_input()) - Xs[o + t]).max()))
            ses.push(tok)
        o += len(s)
check(worst < 1e-10, f"distance-aware story read + interaction block: story-session logits equal the numpy readout (worst {worst:.1e})")
check(wstate < 1e-10, f"distance-aware story read + interaction block: story-session readout_input() equals the frame's readout input (worst {wstate:.1e})")
raises(lambda: qlm.StoryRead(VP, Q, K, W3, value_maps=M3[:2].copy()), "value maps of another window are refused")
raises(lambda: qlm.StoryRead(VP, Q, K, W3, query_bias=U3[:, :2].copy()), "a query bias of another window is refused")
raises(lambda: qlm.StoryRead(VP, Q, K, W3, bias=B3[:2].copy()), "a bias of another window is refused")

raises(lambda: qlm.StoryRead(VP, Q, K[:, :2].copy(), 1), "q and k of different ranks are refused")
raises(lambda: qlm.StoryRead(VP, Q, K, 0), "a window of 0 is refused")
bad = Q.copy()
bad[0, 0] = np.inf
raises(lambda: qlm.StoryRead(VP, bad, K, 1), "a non-finite matrix is refused")
raises(lambda: m.with_story_read(qlm.StoryRead(VP[:-1].copy(), Q, K, 1)), "a value table of another shape is refused by the model")
raises(lambda: m.with_story_read(qlm.StoryRead(VP, Q[:-1].copy(), K, 1)), "queries of another width are refused by the model")
raises(lambda: qlm.StoryCandidates(seqs, sid[:-1], 1, END), "story ids of another length are refused")
raises(lambda: read.reads(m, first[:-1].copy(), cands), "first-pass states of another length are refused")
raises(lambda: read.grads(m, first, cands, C[:-1].copy()), "credit of another length is refused")
check(m.with_story_read(read).with_story_read(None).id == m.id, "with_story_read(None) removes it")

print("FAILED: " + "; ".join(fails) if fails else "all story read checks passed")
sys.exit(1 if fails else 0)
