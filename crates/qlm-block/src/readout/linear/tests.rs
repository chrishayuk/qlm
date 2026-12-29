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
    let h = 1e-6;
    for i in [0, 7, dd * v + 3] {
        let mut wp = w.clone();
        wp[i] += h;
        let mut wm = w.clone();
        wm[i] -= h;
        let fd = (nll_grad(&x, &y, dd, &wp, v).0 - nll_grad(&x, &y, dd, &wm, v).0) / (2.0 * h);
        assert!((fd - g[i]).abs() < 1e-8, "{fd} {}", g[i]);
    }
    // deterministic across calls
    assert_eq!(nll_grad(&x, &y, dd, &w, v).1, g);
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
    let obj = |w: &[f64]| nll_grad(&x, &y, dd, w, v).0 + pen(w);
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
fn the_objective_is_identical_across_thread_counts() {
    let (n, dd, v) = (3000, 4, 9);
    let mut s = 67u64;
    let x: Vec<f64> = (0..n * dd).map(|_| lcg(&mut s)).collect();
    let y: Vec<usize> = (0..n).map(|i| (i * 7 + i / 3) % 7).collect();
    let w: Vec<f64> = (0..(dd + 1) * v).map(|_| lcg(&mut s)).collect();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| nll_grad_l2(&x, &y, dd, &w, v, 0.01, 0.02))
    };
    let one = run(1);
    assert_eq!(run(3), one);
    assert_eq!(run(8), one);
}
