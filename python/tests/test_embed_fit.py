"""Parity of the engine's word-embedding fit (qlm.learn.embed_ppmi, embed_svd) with its reference, q-lm v6/embed.py
(commit 6873f16, sha256 3f01ce64...ac5fc), which built B2Y's embedding.

- PPMI: bit-identical to the reference's scipy arithmetic, reproduced here line for line, on a seeded corpus.
- SVD: both the reference's solver (scikit-learn, randomized) and the engine's (randomized, declared generator) are
  approximate, with an accuracy set by the budget. Checked against an exact numpy SVD of the same matrix: on a PPMI
  matrix with a flat spectrum, the engine's error is within a factor of two of scikit-learn's at the same budget and
  falls below 1e-3 with more power iterations; on a matrix with a spectral gap it is exact to rounding, column by
  column under the same sign convention (scikit-learn's svd_flip on U).
- Errors are refused, never answered partly.

Run: python python/tests/test_embed_fit.py (prints PASS)."""
import math

import numpy as np
import scipy.sparse as sp

from qlm.learn import embed_ppmi, embed_svd

OFFS = (-2, -1, 1, 2)
ALPHA = 0.75
BUDGET = dict(oversample=10, power_iters=7, seed=0, max_sweeps=100)


def corpus(seed, v, n):
    rng = np.random.default_rng(seed)
    # a Zipf-like vocabulary with some structure: words follow their predecessor's class half the time
    out = []
    for _ in range(n):
        k = int(rng.integers(3, 12))
        s = [int(rng.zipf(1.3) - 1) % v]
        for _ in range(k - 1):
            s.append((s[-1] + 1) % v if rng.random() < 0.5 else int(rng.zipf(1.3) - 1) % v)
        out.append(s)
    return out


def reference_ppmi(enc, V):
    """v6/embed.py's PPMI, verbatim in its operations."""
    START, END, V2 = V + 1, V, V + 2
    rows, cols = [], []
    for s in enc:
        seq = np.array([START, START] + list(s) + [END, END], dtype=np.int64)
        for oi, o in enumerate(OFFS):
            w = seq[2:-2]
            c = seq[2 + o: len(seq) - 2 + o]
            rows.append(w)
            cols.append(oi * V2 + c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    M = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(V, len(OFFS) * V2)).tocsr()
    M.sum_duplicates()
    tot = M.sum()
    pw = np.asarray(M.sum(1)).ravel() / tot
    # The transcendental steps are the C library's scalar log and pow, as the engine's f64::ln and
    # f64::powf are: numpy's vectorised log and power (x86_64 SIMD) can differ from them by an ulp,
    # and on macOS arm64, where B2Y's embedding was computed, numpy uses the C library itself.
    pc = np.array([math.pow(x, 0.75) for x in np.asarray(M.sum(0)).ravel()])
    pc /= pc.sum()
    M = M.tocoo()
    pmi = np.array([math.log(x) for x in M.data / tot / (pw[M.row] * pc[M.col])])
    keep = pmi > 0
    P = sp.csr_matrix((pmi[keep], (M.row[keep], M.col[keep])), shape=M.shape)
    P.sort_indices()
    return P


def engine_ppmi(enc, V):
    indptr, indices, data, shape = embed_ppmi(enc, V, list(OFFS), ALPHA)
    return sp.csr_matrix((data, indices.astype(np.int64), indptr.astype(np.int64)), shape=shape)


def check_ppmi():
    for seed, v, n in [(0, 40, 300), (1, 200, 2000), (2, 7, 50)]:
        enc = corpus(seed, v, n)
        want, got = reference_ppmi(enc, v), engine_ppmi(enc, v)
        assert want.shape == got.shape
        assert np.array_equal(want.indptr, got.indptr), seed
        assert np.array_equal(want.indices, got.indices), seed
        # bit for bit: the same operations in the same order
        assert np.array_equal(want.data.view(np.uint64), got.data.view(np.uint64)), (
            seed, np.max(np.abs(want.data - got.data)))
    print("ok: PPMI bit-identical to the reference on 3 corpora")


def flip(u):
    big = np.argmax(np.abs(u), axis=0)
    return u * np.sign(u[big, np.arange(u.shape[1])])


def svd_of(P, d, **budget):
    return embed_svd(P.indptr.astype(np.uint64), P.indices.astype(np.uint64), P.data, P.shape, d, **budget)


def rel_error(E, S):
    s = np.linalg.norm(E, axis=0) ** 2  # E = U sqrt(S): column norms squared are S
    return np.max(np.abs(s / S[:E.shape[1]] - 1)), s


def check_svd():
    from sklearn.utils.extmath import randomized_svd
    d = 16
    # (1) a PPMI matrix with a flat spectrum: the randomized solver is approximate, the budget sets its accuracy
    P = engine_ppmi(corpus(3, 150, 3000), 150)
    U, S, _ = np.linalg.svd(P.toarray(), full_matrices=False)
    E = svd_of(P, d, **BUDGET)
    assert E.shape == (150, d)
    err, _ = rel_error(E, S)
    _, s_ref, _ = randomized_svd(P, d, n_oversamples=BUDGET["oversample"], n_iter=BUDGET["power_iters"], random_state=0)
    ref_err = np.max(np.abs(s_ref / S[:d] - 1))
    # the reference's solver at the same budget is no better than twice the engine's error, and vice versa
    assert err <= 2 * ref_err and ref_err <= 2 * err, (err, ref_err)
    err20, _ = rel_error(svd_of(P, d, **dict(BUDGET, power_iters=20)), S)
    assert err20 < 1e-3 and err20 < err / 10, (err, err20)
    # deterministic in its inputs and budget
    assert np.array_equal(E, svd_of(P, d, **BUDGET))
    # (2) a matrix with a spectral gap after the rank: exact to rounding, column by column after the sign convention
    rng = np.random.default_rng(5)
    L, R = rng.standard_normal((120, d)), rng.standard_normal((90, d))
    dense = (L * np.linspace(10, 3, d)) @ R.T + 1e-3 * rng.standard_normal((120, 90))
    G = sp.csr_matrix(dense)
    Ug, Sg, _ = np.linalg.svd(dense, full_matrices=False)
    Eg = svd_of(G, d, **BUDGET)
    gerr, sg = rel_error(Eg, Sg)
    assert gerr < 1e-9, gerr
    assert np.max(np.abs(Eg / np.sqrt(sg) - flip(Ug[:, :d]))) < 1e-6
    print(f"ok: SVD error {err:.1e} at the reference budget (scikit-learn's {ref_err:.1e}), {err20:.1e} at 20 "
          f"power iterations, {gerr:.1e} with a spectral gap; deterministic")


def check_refusals():
    def refused(f, *a, **k):
        try:
            f(*a, **k)
        except ValueError:
            return True
        return False
    assert refused(embed_ppmi, [[0, 5]], 3, list(OFFS), ALPHA)
    assert refused(embed_ppmi, [[0]], 3, [0], ALPHA)
    assert refused(embed_ppmi, [[0]], 3, list(OFFS), 1.5)
    assert refused(embed_ppmi, [], 3, list(OFFS), ALPHA)
    P = engine_ppmi(corpus(4, 20, 100), 20)
    args = (P.indptr.astype(np.uint64), P.indices.astype(np.uint64), P.data, P.shape)
    assert refused(embed_svd, *args, 0, **BUDGET)
    assert refused(embed_svd, *args, 21, **BUDGET)
    assert refused(embed_svd, *args, 4, **dict(BUDGET, max_sweeps=0))
    bad = P.data.copy(); bad[0] = np.nan
    assert refused(embed_svd, args[0], args[1], bad, P.shape, 4, **BUDGET)
    # guardian, 1ca81c9d: an intermediate offset past the entries was a panic, not a refusal
    u = lambda xs: np.array(xs, dtype=np.uint64)
    assert refused(embed_svd, u([0, 2, 1]), u([0]), np.array([1.0]), (2, 1), 1, **BUDGET)
    assert refused(embed_svd, u([0, 1, 1]), u([0]), np.array([1.0]), (2, 1), 2, **BUDGET)  # rank above cols
    assert refused(embed_svd, *args, 4, **dict(BUDGET, oversample=2**64 - 1))  # rank + oversample overflows
    assert refused(embed_ppmi, [[0]], 3, [-2**63], ALPHA)  # no i64 magnitude
    print("ok: malformed input and budgets are refused")


check_ppmi()
check_svd()
check_refusals()
print("PASS")
