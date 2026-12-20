//! The linear-softmax readout's kernels and fitting objective: P(y | x) =
//! softmax(x W[..D] + W[D]) over V classes. [`super::Readout`] runs the forward pass with
//! [`logits_into`].
//!
//! The objective is the mean negative log-likelihood and its gradient with respect to the
//! whole (D + 1) x V weight matrix (the last row is the bias), as in the reference
//! (`q-lm/v6/fblock.py`, `nll`). The optimiser is not here: the caller (SciPy's L-BFGS in the
//! research layer) drives it, so the engine provides only the expensive part.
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

/// Summed negative log-likelihood (nats) of rows lo..hi, and optionally the summed gradient.
#[allow(clippy::too_many_arguments)]
/// What a group pass accumulates besides the NLL.
enum Mode<'a> {
    Nll,
    /// The weight gradient, (dd + 1) x v, accumulated.
    W(&'a mut [f64]),
    /// The input gradient for columns c0..c1 of this group's rows, (hi - lo) x (c1 - c0).
    Input(&'a mut [f64], usize, usize),
}

#[allow(clippy::too_many_arguments)]
fn group_stats(
    x: &[f64],
    y: &[usize],
    lo: usize,
    hi: usize,
    dd: usize,
    w: &[f64],
    v: usize,
    mut mode: Mode<'_>,
) -> f64 {
    let mut tot = 0.0;
    let mut s = vec![0.0; CHUNK * v];
    let want_p = !matches!(mode, Mode::Nll);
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
            if want_p {
                let inv = 1.0 / z;
                for e in row.iter_mut() {
                    *e *= inv;
                }
                row[yy] -= 1.0;
            }
        }
        if let Mode::Input(o, c0, c1) = &mut mode {
            // o[rows] = e (m x v) . W[c0..c1]^T (v x nc)
            assert!(*c0 <= *c1 && *c1 <= dd + 1 && w.len() == (dd + 1) * v);
            let nc = *c1 - *c0;
            if nc > 0 {
                let out = &mut o[(r0 - lo) * nc..(r0 - lo + m) * nc];
                // SAFETY: sm is m x v (row stride v): sm.len() = m * v by its slice. The second operand is W's rows
                // c0..c1 read transposed (v x nc, row stride 1, column stride v): the largest index read is
                // c0 * v + (v - 1) + (nc - 1) * v = c1 * v - 1 < (dd + 1) * v = w.len(), asserted above. out is
                // m x nc (row stride nc), exactly its slice. out is a &mut slice of o, distinct from sm and w.
                unsafe {
                    matrixmultiply::dgemm(
                        m,
                        v,
                        nc,
                        1.0,
                        sm.as_ptr(),
                        v as isize,
                        1,
                        w.as_ptr().add(*c0 * v),
                        1,
                        v as isize,
                        0.0,
                        out.as_mut_ptr(),
                        nc as isize,
                        1,
                    );
                }
            }
        }
        if let Mode::W(gr) = &mut mode {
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
            let t = group_stats(x, y, lo, hi, dd, w, v, Mode::W(&mut g));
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

/// The penalised readout objective over *grouped* classes, in (optionally) rescaled coordinates.
///
/// Class c stands for `mult[c]` interchangeable classes (classes unseen in training are
/// interchangeable under the penalised objective, so at its unique optimum they share one column).
/// With r_c = 1 / sqrt(mult[c]) when `rescale`, else 1, the parameters theta ((dd + 1) x v,
/// row-major, last row the bias) map to W[.., c] = r_c theta[.., c] and the logit of each member
/// of group c is x . W[..dd, c] + W[dd, c] + ln mult[c]. The objective is
///     mean NLL (each target is one member of its group) + lam_w/2 sum_c mult[c] |W[..dd, c]|^2
///                                                     + lam_b/2 sum_c mult[c] W[dd, c]^2,
/// which equals the full-vocabulary `nll_grad_l2` objective at the expanded W (every member of a
/// group given its group's column). A target in a group of multiplicity m is one particular member:
/// its probability is the group's probability / m, so its loss carries + ln m (a constant, so the
/// gradient is unchanged). Returns the objective and its gradient with respect to theta.
/// Rescaling is an exact change of coordinates that equalises the curvature of large groups.
#[allow(clippy::too_many_arguments)]
pub fn grouped_nll_grad_l2(
    x: &[f64],
    y: &[usize],
    dd: usize,
    theta: &[f64],
    v: usize,
    mult: &[f64],
    lam_w: f64,
    lam_b: f64,
    rescale: bool,
) -> (f64, Vec<f64>) {
    assert_eq!(theta.len(), (dd + 1) * v);
    assert_eq!(mult.len(), v);
    assert!(
        mult.iter().all(|&m| m >= 1.0),
        "multiplicities must be >= 1"
    );
    assert!(
        lam_w >= 0.0 && lam_b >= 0.0,
        "penalties must be non-negative"
    );
    let r: Vec<f64> = mult
        .iter()
        .map(|&m| if rescale { 1.0 / m.sqrt() } else { 1.0 })
        .collect();
    // W with the logit offsets folded into the bias row
    let mut w = vec![0.0; (dd + 1) * v];
    for k in 0..=dd {
        for c in 0..v {
            w[k * v + c] = r[c] * theta[k * v + c];
        }
    }
    let (f0, mut g) = {
        let mut wo = w.clone();
        for c in 0..v {
            wo[dd * v + c] += mult[c].ln();
        }
        nll_grad(x, y, dd, &wo, v)
    };
    let mut pen = 0.0;
    for k in 0..=dd {
        let lam = if k < dd { lam_w } else { lam_b };
        for c in 0..v {
            let i = k * v + c;
            pen += 0.5 * lam * mult[c] * w[i] * w[i];
            g[i] = r[c] * (g[i] + lam * mult[c] * w[i]);
        }
    }
    let n = y.len().max(1) as f64;
    let member: f64 = y.iter().map(|&t| mult[t].ln()).sum::<f64>() / n;
    (f0 + pen + member, g)
}

/// The soft-tied readout objective over grouped classes: the grouped penalised objective with a
/// per-row penalty pulled towards a scaled prior.
///
/// Same parameterisation as [`grouped_nll_grad_l2`] (theta is (dd + 1) x v, row-major, the last
/// row the bias; `W[.., c] = r_c theta[.., c]` with `r_c = 1 / sqrt(mult[c])` when `rescale`,
/// else 1; each member of group c has logit `x . W[..dd, c] + W[dd, c] + ln mult[c]`). The
/// objective is
///
/// ```text
/// mean NLL + sum_k lam_rows[k]/2 sum_c mult[c] (W[k, c] - beta P[k, c])^2
///          + lam_b/2 sum_c mult[c] W[dd, c]^2
/// ```
///
/// where P (dd x v, row-major) is the prior, one column per group, and beta a free scalar.
///
/// The soft tie of the q-lm reference (`v6/explore_tie_ctrl.py`, `fit_tied`) is
/// W = [W_C; W_R; b] with lam_rows = lam_w on the D current-word rows and lam_t on the D read
/// rows, and P = [0; E^T]. Then the penalty is
/// `lam_w/2 |W_C|^2 + lam_t/2 |W_R - beta E^T|^2 + lam_b/2 |b|^2`. beta = 0 is the untied control with the same penalties, and a permuted
/// prior is the shuffled control.
///
/// **Grouping.** The objective is strictly convex in W for fixed beta when every lam is
/// positive. So classes that never occur as targets *and* share a prior column are
/// interchangeable, and share one column at the optimum. Such a group, of multiplicity m, is one
/// column here: its logit carries + ln m, and its penalty and its part of the beta gradient carry
/// m. Classes with distinct priors must stay separate even if unseen. The caller builds the
/// groups; P's column for a group is its members' common prior. With every multiplicity 1 and no
/// rescaling this is exactly the full-vocabulary objective.
///
/// Returns (objective, gradient with respect to theta, derivative with respect to beta), where
/// `d/dbeta = -sum_k lam_rows[k] sum_c mult[c] (W[k, c] - beta P[k, c]) P[k, c]`.
///
/// An empty `prior` means P = 0. With P = 0 (or beta = 0) and lam_rows all lam_w, the objective
/// and gradient are bit-identical to [`grouped_nll_grad_l2`].
#[allow(clippy::too_many_arguments)]
pub fn grouped_tied_nll_grad(
    x: &[f64],
    y: &[usize],
    dd: usize,
    theta: &[f64],
    v: usize,
    mult: &[f64],
    lam_rows: &[f64],
    lam_b: f64,
    prior: &[f64],
    beta: f64,
    rescale: bool,
) -> (f64, Vec<f64>, f64) {
    assert_eq!(theta.len(), (dd + 1) * v);
    assert_eq!(mult.len(), v);
    assert_eq!(lam_rows.len(), dd, "one penalty per weight row");
    assert!(
        prior.is_empty() || prior.len() == dd * v,
        "the prior is dd x v (or empty for none)"
    );
    assert!(
        mult.iter().all(|&m| m >= 1.0),
        "multiplicities must be >= 1"
    );
    assert!(
        lam_rows.iter().all(|&l| l >= 0.0) && lam_b >= 0.0,
        "penalties must be non-negative"
    );
    assert!(beta.is_finite(), "beta must be finite");
    let r: Vec<f64> = mult
        .iter()
        .map(|&m| if rescale { 1.0 / m.sqrt() } else { 1.0 })
        .collect();
    let mut w = vec![0.0; (dd + 1) * v];
    for k in 0..=dd {
        for c in 0..v {
            w[k * v + c] = r[c] * theta[k * v + c];
        }
    }
    let (f0, mut g) = {
        let mut wo = w.clone();
        for c in 0..v {
            wo[dd * v + c] += mult[c].ln();
        }
        nll_grad(x, y, dd, &wo, v)
    };
    let mut pen = 0.0;
    let mut gbeta = 0.0;
    for k in 0..=dd {
        let lam = if k < dd { lam_rows[k] } else { lam_b };
        for c in 0..v {
            let i = k * v + c;
            let pk = if k < dd && !prior.is_empty() {
                prior[i]
            } else {
                0.0
            };
            let d = w[i] - beta * pk;
            pen += 0.5 * lam * mult[c] * d * d;
            g[i] = r[c] * (g[i] + lam * mult[c] * d);
            gbeta -= lam * mult[c] * d * pk;
        }
    }
    let n = y.len().max(1) as f64;
    let member: f64 = y.iter().map(|&t| mult[t].ln()).sum::<f64>() / n;
    (f0 + pen + member, g, gbeta)
}

/// Mean negative log-likelihood (nats) only (no gradient buffers).
pub fn nll(x: &[f64], y: &[usize], dd: usize, w: &[f64], v: usize) -> f64 {
    let n = y.len();
    assert_eq!(x.len(), n * dd);
    let parts: Vec<f64> = group_bounds(n)
        .into_par_iter()
        .map(|(lo, hi)| group_stats(x, y, lo, hi, dd, w, v, Mode::Nll))
        .collect();
    parts.iter().sum::<f64>() / n.max(1) as f64
}

/// Mean negative log-likelihood (nats) and its gradient with respect to the input columns
/// c0..c1 of X, with the readout fixed: dX[r, c - c0] = (1/n) sum_j (p_rj - [j = y_r]) W[c, j].
/// Returned row-major, n x (c1 - c0). This is the readout's credit to whatever produced those
/// columns (attention's read, in the alternating attention step). Same grouping as `nll_grad`,
/// so deterministic.
pub fn nll_grad_input(
    x: &[f64],
    y: &[usize],
    dd: usize,
    w: &[f64],
    v: usize,
    c0: usize,
    c1: usize,
) -> (f64, Vec<f64>) {
    let n = y.len();
    assert_eq!(x.len(), n * dd);
    assert_eq!(w.len(), (dd + 1) * v);
    assert!(c0 <= c1 && c1 <= dd, "columns out of range");
    assert!(y.iter().all(|&t| t < v), "a target is out of range");
    let nc = c1 - c0;
    let parts: Vec<(f64, Vec<f64>)> = group_bounds(n)
        .into_par_iter()
        .map(|(lo, hi)| {
            let mut o = vec![0.0; (hi - lo) * nc];
            let t = group_stats(x, y, lo, hi, dd, w, v, Mode::Input(&mut o, c0, c1));
            (t, o)
        })
        .collect();
    let inv = 1.0 / n.max(1) as f64;
    let mut tot = 0.0;
    let mut out = Vec::with_capacity(n * nc);
    for (t, o) in parts {
        tot += t;
        out.extend(o.into_iter().map(|a| a * inv));
    }
    (tot * inv, out)
}

#[cfg(test)]
mod tests;
