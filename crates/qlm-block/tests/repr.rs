//! Value-representation learning by graph walk: the read graph's objective equals the model's own
//! forward pass; its gradient is exact; row-wise Newton walks reach the joint optimum (an
//! independent full-Hessian Newton solve); bounded consumer chunks do not change the algorithm.

use qlm_block::*;

fn f1() -> (Model, Vec<Vec<usize>>) {
    let m = synth::model(synth::Sizes::SMALL, false, 31);
    let seqs: Vec<Vec<usize>> = (0..25)
        .map(|i| synth::sentence(6 + i % 9, m.v, 300 + i as u64))
        .collect();
    (m, seqs)
}

fn table(m: &Model) -> Vec<f64> {
    (0..m.embed.rows()).flat_map(|k| m.embed.row(k)).collect()
}

#[test]
fn the_objective_is_the_models_own_loss_with_the_value_table_swapped_in() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let mut s = 9u64;
    for vals in [
        v0.clone(),
        v0.iter()
            .map(|x| x + 0.3 * synth::lcg(&mut s))
            .collect::<Vec<f64>>(),
    ] {
        let (f, _, _) = g.objective(&vals, &v0, 0.0);
        let mv = m
            .clone()
            .with_values(Embeddings::dense(m.d(), vals.clone()));
        // routes are frozen at the embedding's addressing, so the model must run with those routes
        let nats: f64 = seqs
            .iter()
            .map(|q| {
                -mv.run(q, &Policy::Explicit(m.routes(q, &Policy::Threshold)))
                    .logp
                    .iter()
                    .sum::<f64>()
            })
            .sum::<f64>();
        assert!((f - nats).abs() <= 1e-10 * nats.abs(), "{f} vs {nats}");
    }
    // the reverse index holds exactly the forward entries
    let fwd: f64 = g.fwd_val.iter().sum();
    let rev: f64 = g.rev_val.iter().sum();
    assert!((fwd - rev).abs() < 1e-12 && g.fwd_val.len() == g.rev_val.len());
}

#[test]
fn the_joint_gradient_is_exact() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let mut s = 4u64;
    let vals: Vec<f64> = v0.iter().map(|x| x + 0.2 * synth::lcg(&mut s)).collect();
    let (_, grad, _) = g.objective(&vals, &v0, 0.3);
    let used: Vec<usize> = (0..g.rows)
        .filter(|&j| !g.consumers(j).0.is_empty())
        .take(5)
        .collect();
    for &j in &used {
        for k in [0, g.d - 1] {
            let i = j * g.d + k;
            let h = 1e-6;
            let (mut p, mut q) = (vals.clone(), vals.clone());
            p[i] += h;
            q[i] -= h;
            let fd = (g.objective(&p, &v0, 0.3).0 - g.objective(&q, &v0, 0.3).0) / (2.0 * h);
            assert!(
                (fd - grad[i]).abs() < 1e-6 * (1.0 + fd.abs()),
                "row {j} dim {k}: {fd} vs {}",
                grad[i]
            );
        }
    }
}

/// An independent reference: full Newton on the joint problem (small enough for a dense Hessian).
fn joint_newton(g: &ReadGraph, v0: &[f64], lambda: f64) -> Vec<f64> {
    let p = g.rows * g.d;
    let mut v = v0.to_vec();
    for _ in 0..60 {
        let (f, grad, _) = g.objective(&v, v0, lambda);
        if grad.iter().map(|x| x * x).sum::<f64>().sqrt() < 1e-11 {
            break;
        }
        let mut h = vec![0.0; p * p];
        for i in 0..p {
            h[i * p + i] = 2.0 * lambda;
        }
        for t in 0..g.n {
            let z = g.logits(t, &v);
            let s = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = z.iter().map(|x| (x - s).exp()).collect();
            let zs: f64 = e.iter().sum();
            let pr: Vec<f64> = e.iter().map(|x| x / zs).collect();
            // J[(k,l), c] = A_tk W_R[l][c]
            let ents: Vec<(usize, f64)> = (g.fwd_ptr[t]..g.fwd_ptr[t + 1])
                .map(|e| (g.fwd_tok[e] as usize, g.fwd_val[e]))
                .collect();
            for &(k1, a1) in &ents {
                for l1 in 0..g.d {
                    let r1 = &g.w_r[l1 * g.v1..(l1 + 1) * g.v1];
                    let wp1: f64 = r1.iter().zip(&pr).map(|(a, b)| a * b).sum();
                    for &(k2, a2) in &ents {
                        for l2 in 0..g.d {
                            let r2 = &g.w_r[l2 * g.v1..(l2 + 1) * g.v1];
                            let wp2: f64 = r2.iter().zip(&pr).map(|(a, b)| a * b).sum();
                            let s2: f64 = r1
                                .iter()
                                .zip(r2)
                                .zip(&pr)
                                .map(|((x, y), q)| x * y * q)
                                .sum();
                            h[(k1 * g.d + l1) * p + k2 * g.d + l2] += a1 * a2 * (s2 - wp1 * wp2);
                        }
                    }
                }
            }
        }
        // solve H x = grad by Gaussian elimination (dense, SPD)
        let mut a = h.clone();
        let mut b = grad.clone();
        for c in 0..p {
            let piv = a[c * p + c];
            for r in c + 1..p {
                let fct = a[r * p + c] / piv;
                if fct != 0.0 {
                    for k in c..p {
                        a[r * p + k] -= fct * a[c * p + k];
                    }
                    b[r] -= fct * b[c];
                }
            }
        }
        let mut x = vec![0.0; p];
        for r in (0..p).rev() {
            let s: f64 = (r + 1..p).map(|k| a[r * p + k] * x[k]).sum();
            x[r] = (b[r] - s) / a[r * p + r];
        }
        let mut step = 1.0;
        loop {
            let trial: Vec<f64> = v.iter().zip(&x).map(|(a, s)| a - step * s).collect();
            if g.objective(&trial, v0, lambda).0 <= f || step < 1e-8 {
                v = trial;
                break;
            }
            step *= 0.5;
        }
    }
    v
}

#[test]
fn row_newton_walks_reach_the_joint_optimum() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let lambda = 0.05;
    let reference = joint_newton(&g, &v0, lambda);
    let fref = g.objective(&reference, &v0, lambda).0;
    let mut v = v0.clone();
    let mut work = Work::default();
    let mut last = g.objective(&v, &v0, lambda).0;
    for _sweep in 0..200 {
        for j in 0..g.rows {
            g.row_newton(j, &mut v, &v0, lambda, usize::MAX, 1e-12, 30, &mut work);
        }
        let f = g.objective(&v, &v0, lambda).0;
        assert!(
            f <= last + 1e-12,
            "the objective never increases across sweeps"
        );
        if last - f < 1e-13 {
            break;
        }
        last = f;
    }
    let f = g.objective(&v, &v0, lambda).0;
    assert!(
        (f - fref).abs() < 1e-9 * fref.abs(),
        "{f} vs reference {fref}"
    );
    let dv = v
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(dv < 1e-5, "max |V - V_ref| {dv}");
    assert!(work.positions > 0 && work.products > 0);
}

#[test]
fn bounded_consumer_chunks_do_not_change_the_row_update() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let j = (0..g.rows).max_by_key(|&j| g.consumers(j).0.len()).unwrap();
    assert!(g.consumers(j).0.len() > 4, "a row with several consumers");
    let (mut a, mut b) = (v0.clone(), v0.clone());
    let (mut wa, mut wb) = (Work::default(), Work::default());
    let ra = g.row_newton(j, &mut a, &v0, 0.05, usize::MAX, 1e-12, 30, &mut wa);
    let rb = g.row_newton(j, &mut b, &v0, 0.05, 2, 1e-12, 30, &mut wb);
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-12);
    }
    assert!((ra.0 - rb.0).abs() < 1e-10);
    assert!(
        wb.products > wa.products,
        "chunked recomputes logits: {wb:?} vs cached {wa:?}"
    );
}

#[test]
fn f3_is_refused() {
    let m = synth::model(synth::Sizes::SMALL, true, 1);
    assert!(
        ReadGraph::build(&m, &[synth::sentence(5, m.v, 1)], &Policy::Threshold)
            .unwrap_err()
            .contains("non-convex")
    );
}
