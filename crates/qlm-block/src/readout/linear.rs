//! The linear-softmax readout's kernels and fitting objective: P(y | x) =
//! softmax(x W[..D] + W[D]) over V classes. [`super::Readout`] runs the forward pass with
//! [`logits_into`].
//!
//! The objective is the mean negative log-likelihood and its gradient with respect to the
//! whole (D + 1) x V weight matrix (the last row is the bias), as in the reference
//! (`q-lm/v6/fblock.py`, `nll`). The optimiser is `crate::fit`'s.
//!
//! **Deterministic.** Rows are split into a fixed number of contiguous groups (independent of
//! the thread count); each group is summed in row order, and the groups are merged in group
//! order. Results are identical across runs and machines with the same group count. They are
//! not bit-identical to numpy (whose BLAS and pairwise sums group differently); parity is
//! checked to a stated tolerance.

mod row;

use rayon::prelude::*;

/// Rows per matrix product inside a group.
pub const CHUNK: usize = 256;
/// Fixed number of reduction groups (so results do not depend on the thread count).
pub const GROUPS: usize = 64;

/// out (m x v) = x (m x dd) . W[..dd] (dd x v) + W[dd], all row-major.
pub fn logits_into(x: &[f64], m: usize, dd: usize, w: &[f64], v: usize, out: &mut [f64]) {
    assert_eq!(x.len(), m * dd);
    assert_eq!(w.len(), (dd + 1) * v);
    assert_eq!(out.len(), m * v);
    let bias = &w[dd * v..];
    for r in 0..m {
        out[r * v..(r + 1) * v].copy_from_slice(bias);
    }
    if m == 0 || dd == 0 {
        return;
    }
    if m == 1 && cfg!(target_arch = "aarch64") {
        return row::add_product(x, &w[..dd * v], out);
    }
    add_product(x, m, dd, &w[..dd * v], v, out);
}

/// out (m x v) += x (m x dd) . w (dd x v) with the matrix library, the reference for [`row`].
fn add_product(x: &[f64], m: usize, dd: usize, w: &[f64], v: usize, out: &mut [f64]) {
    assert_eq!((x.len(), w.len(), out.len()), (m * dd, dd * v, m * v));
    // SAFETY: the lengths asserted above are exactly the extents dgemm touches: x as m x dd (row stride dd), w as
    // dd x v (row stride v), out as m x v (row stride v). out is a &mut slice, so it aliases neither x nor w.
    unsafe {
        matrixmultiply::dgemm(
            m,
            dd,
            v,
            1.0,
            x.as_ptr(),
            dd as isize,
            1,
            w.as_ptr(),
            v as isize,
            1,
            1.0,
            out.as_mut_ptr(),
            v as isize,
            1,
        );
    }
}

/// Logits for every row (parallel over row chunks).
pub fn logits(x: &[f64], n: usize, dd: usize, w: &[f64], v: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * v];
    out.par_chunks_mut(CHUNK * v)
        .enumerate()
        .for_each(|(c, o)| {
            let lo = c * CHUNK;
            let m = o.len() / v;
            logits_into(&x[lo * dd..(lo + m) * dd], m, dd, w, v, o);
        });
    out
}

fn group_bounds(n: usize) -> Vec<(usize, usize)> {
    let g = GROUPS.min(n.max(1));
    (0..g)
        .map(|i| (i * n / g, (i + 1) * n / g))
        .filter(|(a, b)| b > a)
        .collect()
}

/// Summed negative log-likelihood (nats) of rows lo..hi. Adds the summed weight gradient, (dd + 1) x v, to `gr`.
#[allow(clippy::too_many_arguments)]
fn group_stats(
    x: &[f64],
    y: &[usize],
    lo: usize,
    hi: usize,
    dd: usize,
    w: &[f64],
    v: usize,
    gr: &mut [f64],
) -> f64 {
    let mut tot = 0.0;
    let mut s = vec![0.0; CHUNK * v];
    let mut r0 = lo;
    while r0 < hi {
        let m = CHUNK.min(hi - r0);
        let sm = &mut s[..m * v];
        let xc = &x[r0 * dd..(r0 + m) * dd];
        logits_into(xc, m, dd, w, v, sm);
        for r in 0..m {
            let row = &mut sm[r * v..(r + 1) * v];
            let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut z = 0.0;
            for e in row.iter_mut() {
                *e = (*e - mx).exp();
                z += *e;
            }
            let yy = y[r0 + r];
            tot -= row[yy].ln() - z.ln();
            let inv = 1.0 / z;
            for e in row.iter_mut() {
                *e *= inv;
            }
            row[yy] -= 1.0;
        }
        // grad[..dd] += xc^T (dd x m) . e (m x v); grad[dd] += column sums of e
        assert!(gr.len() >= dd * v);
        // SAFETY: xc is read transposed as dd x m (row stride 1, column stride dd): its largest index is
        // (dd - 1) + (m - 1) * dd = m * dd - 1 < xc.len() = m * dd, by its slice. sm is m x v (row stride v),
        // exactly its slice. gr's first dd * v elements are written (row stride v), asserted above. gr is a
        // &mut slice, distinct from xc (a slice of x) and sm (this pass's scratch).
        unsafe {
            matrixmultiply::dgemm(
                dd,
                m,
                v,
                1.0,
                xc.as_ptr(),
                1,
                dd as isize,
                sm.as_ptr(),
                v as isize,
                1,
                1.0,
                gr.as_mut_ptr(),
                v as isize,
                1,
            );
        }
        let gb = &mut gr[dd * v..];
        for r in 0..m {
            for (a, b) in gb.iter_mut().zip(&sm[r * v..(r + 1) * v]) {
                *a += b;
            }
        }
        r0 += m;
    }
    tot
}

/// Mean negative log-likelihood (nats) and its gradient (mean over rows; (dd + 1) x v,
/// row-major), the reference's `nll` with no penalty. Deterministic (fixed groups).
pub fn nll_grad(x: &[f64], y: &[usize], dd: usize, w: &[f64], v: usize) -> (f64, Vec<f64>) {
    let n = y.len();
    assert_eq!(x.len(), n * dd);
    assert_eq!(w.len(), (dd + 1) * v);
    assert!(y.iter().all(|&t| t < v), "a target is out of range");
    let parts: Vec<(f64, Vec<f64>)> = group_bounds(n)
        .into_par_iter()
        .map(|(lo, hi)| {
            let mut g = vec![0.0; (dd + 1) * v];
            let t = group_stats(x, y, lo, hi, dd, w, v, &mut g);
            (t, g)
        })
        .collect();
    let mut tot = 0.0;
    let mut grad = vec![0.0; (dd + 1) * v];
    for (t, g) in parts {
        tot += t;
        for (a, b) in grad.iter_mut().zip(&g) {
            *a += b;
        }
    }
    let inv = 1.0 / n.max(1) as f64;
    grad.iter_mut().for_each(|a| *a *= inv);
    (tot * inv, grad)
}

/// The L2-penalised readout objective and its gradient:
/// f(W) = mean NLL (nats) + (lam_w / 2) ||W[..dd]||^2 + (lam_b / 2) ||W[dd]||^2,
/// with separate strengths for the weight rows and the bias row (the last row). With
/// lam_w > 0 and lam_b > 0 the objective is strictly convex and coercive, so its minimiser
/// exists and is unique. Same grouping as `nll_grad`, so deterministic.
pub fn nll_grad_l2(
    x: &[f64],
    y: &[usize],
    dd: usize,
    w: &[f64],
    v: usize,
    lam_w: f64,
    lam_b: f64,
) -> (f64, Vec<f64>) {
    assert!(
        lam_w >= 0.0 && lam_b >= 0.0,
        "penalties must be non-negative"
    );
    let (mut f, mut g) = nll_grad(x, y, dd, w, v);
    let (wr, br) = w.split_at(dd * v);
    let (gw, gb) = g.split_at_mut(dd * v);
    let mut sw = 0.0;
    for (a, b) in gw.iter_mut().zip(wr) {
        *a += lam_w * b;
        sw += b * b;
    }
    let mut sb = 0.0;
    for (a, b) in gb.iter_mut().zip(br) {
        *a += lam_b * b;
        sb += b * b;
    }
    f += 0.5 * (lam_w * sw + lam_b * sb);
    (f, g)
}

#[cfg(test)]
mod tests;
