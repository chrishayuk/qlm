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
    let (f, g, gb) = grouped_tied_nll_grad(&x, &y, dd, &w, v, &ones, &lam, lb, &prior, beta, false);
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
                grouped_tied_nll_grad(&x, &y, dd, &theta, v, &mult, &lam, 0.02, &prior, 0.9, true)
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
