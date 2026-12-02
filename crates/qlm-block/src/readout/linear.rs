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

/// In place: each row of z (m x v) becomes its log-softmax. Returns nothing.
pub fn log_softmax_rows(z: &mut [f64], v: usize) {
    z.par_chunks_mut(v).for_each(|row| {
        let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut s = 0.0;
        for x in row.iter() {
            s += (x - mx).exp();
        }
        let l = mx + s.ln();
        for x in row.iter_mut() {
            *x -= l;
        }
    });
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
            let nc = *c1 - *c0;
            if nc > 0 {
                let out = &mut o[(r0 - lo) * nc..(r0 - lo + m) * nc];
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
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    fn naive(x: &[f64], y: &[usize], dd: usize, w: &[f64], v: usize) -> (f64, Vec<f64>) {
        let n = y.len();
        let mut tot = 0.0;
        let mut g = vec![0.0; (dd + 1) * v];
        for r in 0..n {
            let mut z: Vec<f64> = (0..v)
                .map(|c| w[dd * v + c] + (0..dd).map(|k| x[r * dd + k] * w[k * v + c]).sum::<f64>())
                .collect();
            let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = z.iter().map(|a| (a - mx).exp()).sum();
            tot -= z[y[r]] - mx - s.ln();
            for (c, zc) in z.iter_mut().enumerate() {
                let p = (*zc - mx).exp() / s - if c == y[r] { 1.0 } else { 0.0 };
                for k in 0..dd {
                    g[k * v + c] += x[r * dd + k] * p;
                }
                g[dd * v + c] += p;
            }
        }
        (tot / n as f64, g.iter().map(|a| a / n as f64).collect())
    }

    #[test]
    fn matches_naive_and_finite_differences() {
        let (n, dd, v) = (700, 5, 13);
        let mut s = 7u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let w: Vec<f64> = (0..(dd + 1) * v).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 7 + i / 3) % v).collect();
        let (f, g) = nll_grad(&x, &y, dd, &w, v);
        let (f0, g0) = naive(&x, &y, dd, &w, v);
        assert!((f - f0).abs() < 1e-13 * f0.abs());
        for (a, b) in g.iter().zip(&g0) {
            assert!((a - b).abs() < 1e-13, "{a} {b}");
        }
        assert!((nll(&x, &y, dd, &w, v) - f).abs() < 1e-15 * f.abs());
        let h = 1e-6;
        for i in [0, 7, dd * v + 3] {
            let mut wp = w.clone();
            wp[i] += h;
            let mut wm = w.clone();
            wm[i] -= h;
            let fd = (nll(&x, &y, dd, &wp, v) - nll(&x, &y, dd, &wm, v)) / (2.0 * h);
            assert!((fd - g[i]).abs() < 1e-8, "{fd} {}", g[i]);
        }
        // deterministic across calls
        assert_eq!(nll_grad(&x, &y, dd, &w, v).1, g);
    }

    #[test]
    fn input_gradient_matches_naive_and_finite_differences() {
        // n spans several groups and chunks, with a ragged last chunk
        let (n, dd, v) = (1300, 6, 11);
        let mut s = 11u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let w: Vec<f64> = (0..(dd + 1) * v).map(|_| 2.0 * lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 5 + i / 7) % v).collect();
        let (c0, c1) = (2, 5);
        let (f, g) = nll_grad_input(&x, &y, dd, &w, v, c0, c1);
        assert!((f - nll(&x, &y, dd, &w, v)).abs() < 1e-15 * f.abs());
        let nc = c1 - c0;
        for r in [0, 1, 255, 256, 700, n - 1] {
            let z: Vec<f64> = (0..v)
                .map(|j| w[dd * v + j] + (0..dd).map(|k| x[r * dd + k] * w[k * v + j]).sum::<f64>())
                .collect();
            let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let zs: f64 = z.iter().map(|a| (a - mx).exp()).sum();
            for c in c0..c1 {
                let want: f64 = (0..v)
                    .map(|j| {
                        ((z[j] - mx).exp() / zs - if j == y[r] { 1.0 } else { 0.0 }) * w[c * v + j]
                    })
                    .sum::<f64>()
                    / n as f64;
                let got = g[r * nc + c - c0];
                assert!((got - want).abs() < 1e-15, "{got} {want}");
            }
        }
        let h = 1e-6;
        for (r, c) in [(3, 2), (900, 4)] {
            let mut xp = x.clone();
            xp[r * dd + c] += h;
            let mut xm = x.clone();
            xm[r * dd + c] -= h;
            let fd = (nll(&xp, &y, dd, &w, v) - nll(&xm, &y, dd, &w, v)) / (2.0 * h);
            assert!(
                (fd - g[r * nc + c - c0]).abs() < 1e-9,
                "{fd} {}",
                g[r * nc + c - c0]
            );
        }
        assert_eq!(nll_grad_input(&x, &y, dd, &w, v, c0, c1).1, g);
        assert!(nll_grad_input(&x, &y, dd, &w, v, 3, 3).1.is_empty());
    }

    #[test]
    fn penalised_matches_naive_and_finite_differences() {
        let (n, dd, v) = (900, 4, 9);
        let mut s = 23u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let w: Vec<f64> = (0..(dd + 1) * v).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 3 + i / 5) % v).collect();
        let (lw, lb) = (0.3, 0.07);
        let (f, g) = nll_grad_l2(&x, &y, dd, &w, v, lw, lb);
        let (f0, g0) = naive(&x, &y, dd, &w, v);
        let pen = |w: &[f64]| {
            0.5 * lw * w[..dd * v].iter().map(|a| a * a).sum::<f64>()
                + 0.5 * lb * w[dd * v..].iter().map(|a| a * a).sum::<f64>()
        };
        assert!((f - f0 - pen(&w)).abs() < 1e-13);
        for (i, (a, b)) in g.iter().zip(&g0).enumerate() {
            let want = b + if i < dd * v { lw } else { lb } * w[i];
            assert!((a - want).abs() < 1e-13, "{a} {want}");
        }
        let obj = |w: &[f64]| nll(&x, &y, dd, w, v) + pen(w);
        let h = 1e-6;
        for i in [0, 5, dd * v - 1, dd * v, dd * v + 8] {
            let mut wp = w.clone();
            wp[i] += h;
            let mut wm = w.clone();
            wm[i] -= h;
            let fd = (obj(&wp) - obj(&wm)) / (2.0 * h);
            assert!((fd - g[i]).abs() < 1e-8, "{fd} {}", g[i]);
        }
        // zero penalties reduce to the unpenalised objective exactly
        assert_eq!(
            nll_grad_l2(&x, &y, dd, &w, v, 0.0, 0.0),
            nll_grad(&x, &y, dd, &w, v)
        );
        assert_eq!(nll_grad_l2(&x, &y, dd, &w, v, lw, lb).1, g);
    }

    #[test]
    fn grouped_equals_full_objective_and_finite_differences() {
        // classes 5..9 never occur as targets; group them as one class of multiplicity 4
        let (n, dd, v) = (600, 3, 9);
        let mut s = 31u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 7 + i / 4) % 5).collect();
        let (lw, lb) = (0.05, 0.02);
        let vg = 6;
        let mult = [1.0, 1.0, 1.0, 1.0, 1.0, 4.0];
        let theta: Vec<f64> = (0..(dd + 1) * vg).map(|_| lcg(&mut s)).collect();
        for rescale in [false, true] {
            let (f, g) = grouped_nll_grad_l2(&x, &y, dd, &theta, vg, &mult, lw, lb, rescale);
            // expand to the full vocabulary and compare with nll_grad_l2
            let r = |c: usize| if rescale { 1.0 / mult[c].sqrt() } else { 1.0 };
            let mut wf = vec![0.0; (dd + 1) * v];
            for k in 0..=dd {
                for c in 0..v {
                    let gc = c.min(5);
                    wf[k * v + c] = r(gc) * theta[k * vg + gc];
                }
            }
            let (ff, gf) = nll_grad_l2(&x, &y, dd, &wf, v, lw, lb);
            assert!((f - ff).abs() < 1e-13 * ff.abs(), "{f} {ff}");
            // chain rule: d/dtheta_gc = r_gc * sum over members of the full gradient
            for k in 0..=dd {
                for gc in 0..vg {
                    let members: Vec<usize> = if gc < 5 { vec![gc] } else { (5..9).collect() };
                    let want: f64 = r(gc) * members.iter().map(|&c| gf[k * v + c]).sum::<f64>();
                    assert!(
                        (g[k * vg + gc] - want).abs() < 1e-13,
                        "{} {want}",
                        g[k * vg + gc]
                    );
                }
            }
            let h = 1e-6;
            for i in [0, 5, dd * vg - 1, dd * vg + 2, dd * vg + 5] {
                let mut tp = theta.clone();
                tp[i] += h;
                let mut tm = theta.clone();
                tm[i] -= h;
                let fd = (grouped_nll_grad_l2(&x, &y, dd, &tp, vg, &mult, lw, lb, rescale).0
                    - grouped_nll_grad_l2(&x, &y, dd, &tm, vg, &mult, lw, lb, rescale).0)
                    / (2.0 * h);
                assert!((fd - g[i]).abs() < 1e-8, "{fd} {}", g[i]);
            }
            assert_eq!(
                grouped_nll_grad_l2(&x, &y, dd, &theta, vg, &mult, lw, lb, rescale).1,
                g
            );
        }
        // all multiplicities 1 and no rescaling: exactly the full penalised objective
        let ones = vec![1.0; v];
        let th: Vec<f64> = (0..(dd + 1) * v).map(|_| lcg(&mut s)).collect();
        assert_eq!(
            grouped_nll_grad_l2(&x, &y, dd, &th, v, &ones, lw, lb, false),
            nll_grad_l2(&x, &y, dd, &th, v, lw, lb)
        );
    }

    /// The tied objective written out directly over the full vocabulary (no grouping):
    /// the reference's `fit_tied` objective, with per-row penalties.
    #[allow(clippy::too_many_arguments)]
    fn naive_tied(
        x: &[f64],
        y: &[usize],
        dd: usize,
        w: &[f64],
        v: usize,
        lam_rows: &[f64],
        lam_b: f64,
        prior: &[f64],
        beta: f64,
    ) -> (f64, Vec<f64>, f64) {
        let (mut f, mut g) = naive(x, y, dd, w, v);
        let mut gb = 0.0;
        for k in 0..dd {
            for c in 0..v {
                let i = k * v + c;
                let d = w[i] - beta * prior[i];
                f += 0.5 * lam_rows[k] * d * d;
                g[i] += lam_rows[k] * d;
                gb -= lam_rows[k] * d * prior[i];
            }
        }
        for c in 0..v {
            let i = dd * v + c;
            f += 0.5 * lam_b * w[i] * w[i];
            g[i] += lam_b * w[i];
        }
        (f, g, gb)
    }

    #[test]
    fn tied_matches_naive_and_finite_differences() {
        // two blocks of rows as in the readout: rows 0..2 untied (lam_w), rows 2..4 tied (lam_t)
        let (n, dd, v) = (800, 4, 10);
        let mut s = 53u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let w: Vec<f64> = (0..(dd + 1) * v).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 7 + i / 3) % v).collect();
        let mut prior = vec![0.0; dd * v];
        for p in prior[2 * v..].iter_mut() {
            *p = 2.0 * lcg(&mut s);
        }
        let lam = [0.02, 0.02, 0.3, 0.3];
        let (lb, beta) = (0.05, 0.7);
        let ones = vec![1.0; v];
        let (f, g, gb) =
            grouped_tied_nll_grad(&x, &y, dd, &w, v, &ones, &lam, lb, &prior, beta, false);
        let (f0, g0, gb0) = naive_tied(&x, &y, dd, &w, v, &lam, lb, &prior, beta);
        assert!((f - f0).abs() < 1e-13 * f0.abs(), "{f} {f0}");
        for (a, b) in g.iter().zip(&g0) {
            assert!((a - b).abs() < 1e-13, "{a} {b}");
        }
        assert!((gb - gb0).abs() < 1e-13 * gb0.abs().max(1.0), "{gb} {gb0}");
        let obj = |w: &[f64], beta: f64| {
            grouped_tied_nll_grad(&x, &y, dd, w, v, &ones, &lam, lb, &prior, beta, false).0
        };
        let h = 1e-6;
        for i in [0, 9, 2 * v + 3, dd * v - 1, dd * v + 4] {
            let mut wp = w.clone();
            wp[i] += h;
            let mut wm = w.clone();
            wm[i] -= h;
            let fd = (obj(&wp, beta) - obj(&wm, beta)) / (2.0 * h);
            assert!((fd - g[i]).abs() < 1e-8, "{fd} {}", g[i]);
        }
        let fd = (obj(&w, beta + h) - obj(&w, beta - h)) / (2.0 * h);
        assert!((fd - gb).abs() < 1e-8, "beta: {fd} {gb}");
        assert_ne!(gb, 0.0);
    }

    #[test]
    fn tied_with_beta_zero_or_no_prior_is_the_grouped_l2_objective() {
        let (n, dd, v) = (500, 3, 7);
        let mut s = 59u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 5 + i / 3) % 5).collect();
        let theta: Vec<f64> = (0..(dd + 1) * v).map(|_| lcg(&mut s)).collect();
        let prior: Vec<f64> = (0..dd * v).map(|_| lcg(&mut s)).collect();
        let mult = [1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 2.0];
        let (lw, lb) = (0.04, 0.01);
        let lam = vec![lw; dd];
        for rescale in [false, true] {
            let want = grouped_nll_grad_l2(&x, &y, dd, &theta, v, &mult, lw, lb, rescale);
            let (f, g, _) =
                grouped_tied_nll_grad(&x, &y, dd, &theta, v, &mult, &lam, lb, &prior, 0.0, rescale);
            assert_eq!((f, g), want, "beta = 0");
            let (f, g, gb) =
                grouped_tied_nll_grad(&x, &y, dd, &theta, v, &mult, &lam, lb, &[], 1.3, rescale);
            assert_eq!((f, g), want, "no prior");
            assert_eq!(gb, 0.0);
        }
    }

    #[test]
    fn tied_grouped_equals_full_with_shared_and_distinct_priors() {
        // classes 0..4 occur as targets with their own priors; classes 4..8 are unseen and share
        // one prior column (one group, multiplicity 4); classes 8 and 9 are unseen with distinct
        // priors, so they stay separate groups (multiplicity 1)
        let (n, dd, v) = (700, 4, 10);
        let mut s = 61u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 7 + i / 4) % 4).collect();
        let group = |c: usize| match c {
            0..=3 => c,
            4..=7 => 4,
            8 => 5,
            _ => 6,
        };
        let vg = 7;
        let mult: [f64; 7] = [1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 1.0];
        let mut pg = vec![0.0; dd * vg];
        for k in 2..dd {
            for c in 0..vg {
                pg[k * vg + c] = 2.0 * lcg(&mut s);
            }
        }
        let mut pf = vec![0.0; dd * v];
        for k in 0..dd {
            for c in 0..v {
                pf[k * v + c] = pg[k * vg + group(c)];
            }
        }
        let lam = [0.03, 0.03, 0.2, 0.2];
        let (lb, beta) = (0.02, 1.4);
        let theta: Vec<f64> = (0..(dd + 1) * vg).map(|_| lcg(&mut s)).collect();
        let ones = vec![1.0; v];
        for rescale in [false, true] {
            let r = |c: usize| if rescale { 1.0 / mult[c].sqrt() } else { 1.0 };
            let (f, g, gb) =
                grouped_tied_nll_grad(&x, &y, dd, &theta, vg, &mult, &lam, lb, &pg, beta, rescale);
            let mut wf = vec![0.0; (dd + 1) * v];
            for k in 0..=dd {
                for c in 0..v {
                    wf[k * v + c] = r(group(c)) * theta[k * vg + group(c)];
                }
            }
            let (ff, gf, gbf) =
                grouped_tied_nll_grad(&x, &y, dd, &wf, v, &ones, &lam, lb, &pf, beta, false);
            assert!((f - ff).abs() < 1e-13 * ff.abs(), "{f} {ff}");
            assert!((gb - gbf).abs() < 1e-12 * gbf.abs().max(1.0), "{gb} {gbf}");
            for k in 0..=dd {
                for gc in 0..vg {
                    let want: f64 = r(gc)
                        * (0..v)
                            .filter(|&c| group(c) == gc)
                            .map(|c| gf[k * v + c])
                            .sum::<f64>();
                    assert!(
                        (g[k * vg + gc] - want).abs() < 1e-13,
                        "{} {want}",
                        g[k * vg + gc]
                    );
                }
            }
            let obj = |t: &[f64], b: f64| {
                grouped_tied_nll_grad(&x, &y, dd, t, vg, &mult, &lam, lb, &pg, b, rescale).0
            };
            let h = 1e-6;
            for i in [0, 3 * vg + 4, dd * vg - 1, dd * vg + 4] {
                let mut tp = theta.clone();
                tp[i] += h;
                let mut tm = theta.clone();
                tm[i] -= h;
                let fd = (obj(&tp, beta) - obj(&tm, beta)) / (2.0 * h);
                assert!((fd - g[i]).abs() < 1e-8, "{fd} {}", g[i]);
            }
            let fd = (obj(&theta, beta + h) - obj(&theta, beta - h)) / (2.0 * h);
            assert!((fd - gb).abs() < 1e-8, "beta: {fd} {gb}");
        }
    }

    #[test]
    fn tied_is_identical_across_thread_counts() {
        let (n, dd, v) = (3000, 4, 9);
        let mut s = 67u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| (i * 7 + i / 3) % 7).collect();
        let theta: Vec<f64> = (0..(dd + 1) * v).map(|_| lcg(&mut s)).collect();
        let prior: Vec<f64> = (0..dd * v).map(|_| lcg(&mut s)).collect();
        let mult = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 5.0];
        let lam = [0.01, 0.01, 0.1, 0.1];
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    grouped_tied_nll_grad(
                        &x, &y, dd, &theta, v, &mult, &lam, 0.02, &prior, 0.9, true,
                    )
                })
        };
        let one = run(1);
        assert_eq!(run(3), one);
        assert_eq!(run(8), one);
    }

    #[test]
    fn grouped_target_in_a_multi_member_group() {
        // classes 3..6 form one group (multiplicity 3) and class 4 occurs as a target
        let (n, dd, v) = (400, 2, 6);
        let mut s = 47u64;
        let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
        let y: Vec<usize> = (0..n).map(|i| [0, 1, 2, 4][(i * 3 + i / 5) % 4]).collect();
        let yg: Vec<usize> = y.iter().map(|&t| t.min(3)).collect();
        let mult = [1.0, 1.0, 1.0, 3.0];
        let theta: Vec<f64> = (0..(dd + 1) * 4).map(|_| lcg(&mut s)).collect();
        let (lw, lb) = (0.01, 0.03);
        for rescale in [false, true] {
            let (f, _) = grouped_nll_grad_l2(&x, &yg, dd, &theta, 4, &mult, lw, lb, rescale);
            let r = |c: usize| if rescale { 1.0 / mult[c].sqrt() } else { 1.0 };
            let mut wf = vec![0.0; (dd + 1) * v];
            for k in 0..=dd {
                for c in 0..v {
                    wf[k * v + c] = r(c.min(3)) * theta[k * 4 + c.min(3)];
                }
            }
            let ff = nll_grad_l2(&x, &y, dd, &wf, v, lw, lb).0;
            assert!((f - ff).abs() < 1e-13 * ff.abs(), "{f} {ff}");
        }
    }
}
