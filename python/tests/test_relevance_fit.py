"""Parity of the engine's least-squares relevance fit (qlm.learn.relevance_inputs, relevance_baseline_map, relevance_fit)
with its reference, q-lm v6/fblock.py lines 69-122 (commit 6873f16, sha256 30488463...a732), reproduced below in its
own numpy operations (the band function, cur_of, the ridge solves with np.linalg.solve).

- ein and eq1: equal to rounding (relative 1e-12): the same normalisations, START the first-word mean.
- A: relative 1e-12 (np.linalg.solve is LU; the engine factors by Cholesky; measured about 2e-15).
- M and bb: relative 1e-12 (the engine forms the same normal equations by running sums; measured about 1e-14).
- Refusals: malformed settings, words out of range, a corpus with no pair.

Run: python python/tests/test_relevance_fit.py (prints PASS).
"""
import numpy as np

from qlm.learn import relevance_baseline_map, relevance_fit, relevance_inputs

DQ, BANDS, RIDGE, FLOOR = 4, (1, 3, 7), 1e-3, 1e-12


def corpus(seed, v, n):
    rng = np.random.default_rng(seed)
    out = [[int(x) for x in rng.integers(0, v, int(rng.integers(1, 14)))] for _ in range(n)]
    out.append(list(range(v))[:20])  # one long sentence: every band
    return out


def reference(E, enc):
    """v6/fblock.py 69-122, its operations in its order."""
    V = E.shape[0]
    END, START = V, V + 1
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    d = E.shape[1]
    first = np.array([s[0] for s in enc if s])
    st = E[first].mean(0)
    Ein = np.vstack([E, np.zeros((1, d)), st / np.linalg.norm(st)])
    Eq = Ein[:, :DQ] / np.maximum(np.linalg.norm(Ein[:, :DQ], axis=1, keepdims=True), 1e-12)
    Eq1 = np.hstack([Eq, np.ones((len(Eq), 1))])

    def band(dist):
        return np.where(dist <= BANDS[0], 0, np.where(dist <= BANDS[1], 1, np.where(dist <= BANDS[2], 2, 3)))

    def cur_of(seq):
        return np.r_[START, seq[:-1]]

    X1 = np.zeros((d + 1, d + 1))
    XY = np.zeros((d + 1, d))
    for s in enc:
        seq = np.array(list(s) + [END])
        c = np.hstack([Ein[cur_of(seq)], np.ones((len(seq), 1))])
        X1 += c.T @ c
        XY += c.T @ Ein[seq]
    A = np.linalg.solve(X1 + 1e-3 * np.trace(X1) / (d + 1) * np.eye(d + 1), XY)
    zhat = lambda cur: np.hstack([Ein[cur], np.ones((len(cur), 1))]) @ A
    P = (DQ + 1) ** 2 + 4
    XtX, Xty = np.zeros((P, P)), np.zeros(P)
    for s in enc:
        seq = np.array(list(s) + [END])
        L = len(seq)
        if L < 3:
            continue
        t, j = np.tril_indices(L, -2)
        cur = cur_of(seq)
        res = Ein[seq] - zhat(cur)
        tgt = np.sum(res[t] * Ein[seq[j]], axis=1)
        X = np.hstack([(Eq1[cur[t]][:, :, None] * Eq1[seq[j]][:, None, :]).reshape(len(t), -1), np.eye(4)[band(t - 1 - j)]])
        XtX += X.T @ X
        Xty += X.T @ tgt
    w = np.linalg.solve(XtX + 1e-3 * np.trace(XtX) / P * np.eye(P), Xty)
    return Ein, Eq1, A, w[:-4].reshape(DQ + 1, DQ + 1), w[-4:]


def rel(a, b):
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1.0))


fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


for seed, v, d, n in [(0, 30, 8, 200), (1, 120, 16, 800)]:
    rng = np.random.default_rng(100 + seed)
    E = rng.standard_normal((v, d))
    enc = corpus(seed, v, n)
    ein_r, eq1_r, A_r, M_r, bb_r = reference(E, enc)
    ein, eq1 = relevance_inputs(E, enc, DQ, FLOOR)
    A = relevance_baseline_map(ein, eq1, enc, RIDGE)
    M, bb = relevance_fit(ein, eq1, A, enc, list(BANDS), RIDGE)
    e1, e2, e3, e4, e5 = rel(ein, ein_r), rel(eq1, eq1_r), rel(A, A_r), rel(M, M_r), rel(bb, bb_r)
    check(e1 < 1e-12 and e2 < 1e-12, f"seed {seed}: ein {e1:.1e}, eq1 {e2:.1e}")
    check(e3 < 1e-12, f"seed {seed}: A {e3:.1e}")
    check(e4 < 1e-12 and e5 < 1e-12, f"seed {seed}: M {e4:.1e}, bb {e5:.1e}")
    M2, bb2 = relevance_fit(ein, eq1, A, enc, list(BANDS), RIDGE)
    check(np.array_equal(M, M2) and np.array_equal(bb, bb2), f"seed {seed}: deterministic")


def refused(what, f):
    try:
        f()
    except ValueError:
        check(True, f"refused: {what}")
        return
    check(False, f"refused: {what}")


E = np.random.default_rng(9).standard_normal((10, 6))
enc = corpus(9, 10, 30)
ein, eq1 = relevance_inputs(E, enc, DQ, FLOOR)
A = relevance_baseline_map(ein, eq1, enc, RIDGE)
refused("dq 0", lambda: relevance_inputs(E, enc, 0, FLOOR))
refused("dq above d", lambda: relevance_inputs(E, enc, 7, FLOOR))
refused("floor 0", lambda: relevance_inputs(E, enc, DQ, 0.0))
refused("a word out of range", lambda: relevance_inputs(E, [[0, 10]], DQ, FLOOR))
refused("no first word", lambda: relevance_inputs(E, [[]], DQ, FLOOR))
refused("bands not increasing", lambda: relevance_fit(ein, eq1, A, enc, [1, 7, 3], RIDGE))
refused("a negative ridge", lambda: relevance_fit(ein, eq1, A, enc, list(BANDS), -1.0))
refused("no pair", lambda: relevance_fit(ein, eq1, A, [[1], [2]], list(BANDS), RIDGE))
refused("a baseline map of the wrong shape", lambda: relevance_fit(ein, eq1, A[:-1], enc, list(BANDS), RIDGE))
# guardian, 931006ea: tables the binding is handed, checked once before any read (these panicked)
refused("an ein of one row", lambda: relevance_baseline_map(ein[:1], eq1[:1], [[0]], RIDGE))
refused("an eq1 of fewer rows than ein", lambda: relevance_fit(ein, eq1[:-1], A, enc, list(BANDS), RIDGE))
refused("an eq1 wider than ein + 1", lambda: relevance_fit(ein, np.ones((ein.shape[0], ein.shape[1] + 2)), A, enc, list(BANDS), RIDGE))
# guardian, 931006ea (recommended): no sentence reaches the beyond band, so its bias is exactly 0
_, bb_far = relevance_fit(ein, eq1, A, enc, [1, 3, 50], RIDGE)
check(bb_far[3] == 0.0 and all(b != 0.0 for b in bb_far[:3]), f"empty beyond band: {bb_far}")

print("FAIL" if fails else "PASS")
raise SystemExit(1 if fails else 0)
