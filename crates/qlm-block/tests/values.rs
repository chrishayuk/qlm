//! Value-representation learning by graph walk: the read graph's objective equals the model's own
//! forward pass; its gradient is exact; row-wise Newton walks reach the joint optimum (an
//! independent full-Hessian Newton solve), as do row-wise L-BFGS walks and joint L-BFGS; bounded
//! consumer chunks do not change the algorithm; a line search that finds no decrease rejects its
//! step.

use qlm_block::*;

fn f1() -> (Model, Vec<Vec<usize>>) {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 31);
    let seqs: Vec<Vec<usize>> = (0..25)
        .map(|i| bench_data::sentence(6 + i % 9, m.v, 300 + i as u64))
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
            .map(|x| x + 0.3 * bench_data::lcg(&mut s))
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
    let vals: Vec<f64> = v0
        .iter()
        .map(|x| x + 0.2 * bench_data::lcg(&mut s))
        .collect();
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
            g.row_apply(
                j,
                &mut v,
                &v0,
                &RowOpts {
                    method: Method::Newton,
                    lambda,
                    max_cached: usize::MAX,
                    tol: 1e-12,
                    max_steps: 30,
                },
                &mut work,
            );
        }
        let f = g.objective(&v, &v0, lambda).0;
        assert!(
            f <= last + 1e-12 * last.abs().max(1.0),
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
    let ra = g.row_apply(
        j,
        &mut a,
        &v0,
        &RowOpts {
            method: Method::Newton,
            lambda: 0.05,
            max_cached: usize::MAX,
            tol: 1e-12,
            max_steps: 30,
        },
        &mut wa,
    );
    let rb = g.row_apply(
        j,
        &mut b,
        &v0,
        &RowOpts {
            method: Method::Newton,
            lambda: 0.05,
            max_cached: 2,
            tol: 1e-12,
            max_steps: 30,
        },
        &mut wb,
    );
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-12);
    }
    assert!((ra.decrease - rb.decrease).abs() < 1e-10 && ra.steps == rb.steps);
    assert!(
        wb.products > wa.products,
        "chunked recomputes logits: {wb:?} vs cached {wa:?}"
    );
}

#[test]
fn f3_is_refused() {
    let m = bench_data::model(bench_data::Sizes::SMALL, true, 1);
    assert!(
        ReadGraph::build(&m, &[bench_data::sentence(5, m.v, 1)], &Policy::Threshold)
            .unwrap_err()
            .contains("non-convex")
    );
}

fn sweep_to_convergence(
    g: &ReadGraph,
    v0: &[f64],
    lambda: f64,
    mut step: impl FnMut(usize, &mut [f64], &mut Work) -> RowResult,
) -> (Vec<f64>, Work) {
    let mut v = v0.to_vec();
    let mut work = Work::default();
    let mut last = g.objective(&v, v0, lambda).0;
    for _sweep in 0..400 {
        for j in 0..g.rows {
            let r = step(j, &mut v, &mut work);
            assert!(
                r.decrease >= 0.0,
                "a row update never increases its part of F"
            );
            // a stall is accepted only at the floating-point floor (tiny gradient)
            assert!(
                r.status != Status::Stalled || r.grad_norm < 1e-6,
                "row {j}: {r:?}"
            );
        }
        let f = g.objective(&v, v0, lambda).0;
        assert!(f <= last + 1e-12 * last.abs().max(1.0));
        if last - f < 1e-13 {
            break;
        }
        last = f;
    }
    (v, work)
}

#[test]
fn row_lbfgs_walks_and_joint_lbfgs_reach_the_joint_newton_optimum() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let lambda = 0.05;
    let reference = joint_newton(&g, &v0, lambda);
    let fref = g.objective(&reference, &v0, lambda).0;
    let close = |v: &[f64], what: &str| {
        let f = g.objective(v, &v0, lambda).0;
        assert!(
            (f - fref).abs() < 1e-9 * fref.abs(),
            "{what}: {f} vs {fref}"
        );
        let dv = v
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(dv < 1e-5, "{what}: max |V - V_ref| {dv}");
    };
    let (vn, wn) = sweep_to_convergence(&g, &v0, lambda, |j, v, w| {
        g.row_apply(
            j,
            v,
            &v0,
            &RowOpts {
                method: Method::Newton,
                lambda,
                max_cached: usize::MAX,
                tol: 1e-10,
                max_steps: 30,
            },
            w,
        )
    });
    close(&vn, "row Newton");
    let (vl, wl) = sweep_to_convergence(&g, &v0, lambda, |j, v, w| {
        g.row_apply(
            j,
            v,
            &v0,
            &RowOpts {
                method: Method::Lbfgs { memory: 8 },
                lambda,
                max_cached: usize::MAX,
                tol: 1e-10,
                max_steps: 100,
            },
            w,
        )
    });
    close(&vl, "row L-BFGS");
    let mut vj = v0.clone();
    let mut wj = Work::default();
    let r = g.joint_lbfgs(&mut vj, &v0, lambda, 1e-9, 5000, 20, &mut wj);
    assert!(
        r.status == Status::Converged || (r.status == Status::Stalled && r.grad_norm < 1e-6),
        "{r:?}"
    );
    close(&vj, "joint L-BFGS");
    // every optimiser reports its work
    for w in [wn, wl, wj] {
        assert!(w.positions > 0 && w.products > 0);
    }
}

#[test]
fn the_newton_hessian_is_formed_only_at_accepted_points() {
    // with a full cache every evaluation visits each consumer once; the Hessian is formed once
    // per accepted point (the start and after each accepted step), never for a trial
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let j = (0..g.rows).max_by_key(|&j| g.consumers(j).0.len()).unwrap();
    let c = g.consumers(j).0.len() as u64;
    let mut v = v0.clone();
    let mut w = Work::default();
    let r = g.row_apply(
        j,
        &mut v,
        &v0,
        &RowOpts {
            method: Method::Newton,
            lambda: 0.05,
            max_cached: usize::MAX,
            tol: 1e-8,
            max_steps: 30,
        },
        &mut w,
    );
    assert_eq!(r.status, Status::Converged, "{r:?}");
    assert_eq!(w.positions, r.evals as u64 * c);
    assert_eq!(w.hessians, (r.steps as u64 + 1) * c);
    assert!(r.evals > 2 * r.steps);
    // L-BFGS never forms one
    let mut wl = Work::default();
    let mut vl = v0.clone();
    g.row_apply(
        j,
        &mut vl,
        &v0,
        &RowOpts {
            method: Method::Lbfgs { memory: 8 },
            lambda: 0.05,
            max_cached: usize::MAX,
            tol: 1e-8,
            max_steps: 100,
        },
        &mut wl,
    );
    assert_eq!(wl.hessians, 0);
}

#[test]
fn a_line_search_without_decrease_rejects_its_step() {
    // at the row's optimum with an impossible tolerance, every further Newton or L-BFGS step is
    // either converged or rejected; the row must not move and F must not increase
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let lambda = 0.05;
    let j = (0..g.rows).max_by_key(|&j| g.consumers(j).0.len()).unwrap();
    let mut v = v0.clone();
    let mut w = Work::default();
    g.row_apply(
        j,
        &mut v,
        &v0,
        &RowOpts {
            method: Method::Newton,
            lambda,
            max_cached: usize::MAX,
            tol: 1e-14,
            max_steps: 50,
        },
        &mut w,
    );
    let f_opt = g.objective(&v, &v0, lambda).0;
    for _ in 0..3 {
        let before = v.clone();
        let rn = g.row_apply(
            j,
            &mut v,
            &v0,
            &RowOpts {
                method: Method::Newton,
                lambda,
                max_cached: usize::MAX,
                tol: 0.0,
                max_steps: 50,
            },
            &mut w,
        );
        let rl = g.row_apply(
            j,
            &mut v,
            &v0,
            &RowOpts {
                method: Method::Lbfgs { memory: 5 },
                lambda,
                max_cached: usize::MAX,
                tol: 0.0,
                max_steps: 50,
            },
            &mut w,
        );
        for r in [rn, rl] {
            assert!(r.decrease >= 0.0 && r.decrease < 1e-9, "{r:?}");
            assert!(
                matches!(r.status, Status::Stalled | Status::Converged),
                "{r:?}"
            );
        }
        let f = g.objective(&v, &v0, lambda).0;
        assert!(f <= f_opt + 1e-12, "{f} > {f_opt}");
        let moved = v
            .iter()
            .zip(&before)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(moved < 1e-7, "a rejected step moved the row by {moved}");
    }
}

#[test]
fn colour_classes_partition_the_read_rows_into_independent_sets() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let classes = g.colour_classes();
    let mut seen = vec![0usize; g.rows];
    for class in &classes {
        let mut at = std::collections::HashSet::new();
        for &j in class {
            seen[j] += 1;
            for &t in g.consumers(j).0 {
                assert!(at.insert(t), "two rows of a class share position {t}");
            }
        }
    }
    for j in 0..g.rows {
        assert_eq!(
            seen[j],
            usize::from(!g.consumers(j).0.is_empty()),
            "row {j}"
        );
    }
}

#[test]
fn a_parallel_sweep_equals_the_sequential_walk_bit_for_bit_and_converges() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let lambda = 0.05;
    let classes = g.colour_classes();
    for method in [Method::Newton, Method::Lbfgs { memory: 8 }] {
        let o = RowOpts {
            method,
            lambda,
            tol: 1e-9,
            max_steps: 60,
            max_cached: 3,
        };
        let mut par = v0.clone();
        let st = g.sweep(&mut par, &v0, &o, &classes);
        let mut seq = v0.clone();
        let mut w = Work::default();
        for &j in classes.iter().flatten() {
            let (dl, _) = g.row_delta(j, &seq, &v0, &o, &mut w);
            for k in 0..g.d {
                seq[j * g.d + k] += dl[k];
            }
        }
        assert_eq!(par, seq, "{method:?}");
        assert_eq!(st.work, w);
        assert_eq!(st.rows, classes.iter().map(Vec::len).sum::<usize>());
        // the summed row decreases equal the decrease of F (rows in a class are independent,
        // and each row's decrease is measured at the table it saw)
        let df = g.objective(&v0, &v0, lambda).0 - g.objective(&par, &v0, lambda).0;
        assert!(
            (df - st.decrease).abs() < 1e-8 * df.abs().max(1.0),
            "{df} vs {}",
            st.decrease
        );
    }
    // sweeps converge to the joint optimum
    let reference = joint_newton(&g, &v0, lambda);
    let fref = g.objective(&reference, &v0, lambda).0;
    let o = RowOpts {
        method: Method::Lbfgs { memory: 8 },
        lambda,
        tol: 1e-10,
        max_steps: 100,
        max_cached: usize::MAX,
    };
    let mut v = v0.clone();
    for _ in 0..400 {
        if g.sweep(&mut v, &v0, &o, &classes).decrease < 1e-13 {
            break;
        }
    }
    let f = g.objective(&v, &v0, lambda).0;
    assert!((f - fref).abs() < 1e-9 * fref.abs(), "{f} vs {fref}");
}

/// A deterministic class map for the fixture: token j -> class j % k (START and END included).
fn classes(m: &Model, k: usize) -> Vec<usize> {
    (0..m.embed.rows()).map(|j| (j * 7 + 3) % k).collect()
}

#[test]
fn shared_class_corrections_are_the_models_own_loss_and_converge() {
    let (m, seqs) = f1();
    let k = 5;
    let map = classes(&m, k);
    let g = ReadGraph::build_mapped(&m, &seqs, &Policy::Threshold, Some((&map, k)), true).unwrap();
    assert_eq!(g.rows, k);
    let e = table(&m);
    let d = m.d();
    let zero = vec![0.0; k * d];
    let mut s = 3u64;
    let u: Vec<f64> = (0..k * d).map(|_| 0.3 * bench_data::lcg(&mut s)).collect();
    for uu in [&zero, &u] {
        // the model with value rows e_j + u_{c(j)}, routes frozen at the embedding's addressing
        let vals: Vec<f64> = (0..m.embed.rows())
            .flat_map(|j| (0..d).map(move |c| (j, c)))
            .map(|(j, c)| e[j * d + c] + uu[map[j] * d + c])
            .collect();
        let mv = m.clone().with_values(Embeddings::dense(d, vals));
        let nats: f64 = seqs
            .iter()
            .map(|q| {
                -mv.run(q, &Policy::Explicit(m.routes(q, &Policy::Threshold)))
                    .logp
                    .iter()
                    .sum::<f64>()
            })
            .sum();
        let (f, _, _) = g.objective(uu, &zero, 0.0);
        assert!((f - nats).abs() <= 1e-10 * nats.abs(), "{f} vs {nats}");
    }
    // the gradient is exact
    let (_, grad, _) = g.objective(&u, &zero, 0.2);
    for i in [0, 3, d + 1, k * d - 1] {
        let h = 1e-6;
        let (mut a, mut b) = (u.clone(), u.clone());
        a[i] += h;
        b[i] -= h;
        let fd = (g.objective(&a, &zero, 0.2).0 - g.objective(&b, &zero, 0.2).0) / (2.0 * h);
        assert!(
            (fd - grad[i]).abs() < 1e-5 * (1.0 + fd.abs()),
            "{i}: {fd} vs {}",
            grad[i]
        );
    }
    // graph-walk sweeps over class rows reach the joint optimum
    let lambda = 0.05;
    let reference = joint_newton(&g, &zero, lambda);
    let fref = g.objective(&reference, &zero, lambda).0;
    let o = RowOpts {
        method: Method::Lbfgs { memory: 8 },
        lambda,
        tol: 1e-10,
        max_steps: 100,
        max_cached: usize::MAX,
    };
    let cl = g.colour_classes();
    let mut v = zero.clone();
    for _ in 0..400 {
        if g.sweep(&mut v, &zero, &o, &cl).decrease < 1e-13 {
            break;
        }
    }
    let f = g.objective(&v, &zero, lambda).0;
    assert!((f - fref).abs() < 1e-9 * fref.abs(), "{f} vs {fref}");
}

#[test]
fn the_identity_map_without_a_fixed_part_is_the_plain_graph() {
    let (m, seqs) = f1();
    let id: Vec<usize> = (0..m.embed.rows()).collect();
    let a = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let b = ReadGraph::build_mapped(&m, &seqs, &Policy::Threshold, Some((&id, id.len())), false)
        .unwrap();
    assert_eq!(
        (a.fwd_tok.clone(), a.fwd_val.clone(), a.rev_pos.clone()),
        (b.fwd_tok.clone(), b.fwd_val.clone(), b.rev_pos.clone())
    );
    let v0 = table(&m);
    assert_eq!(a.objective(&v0, &v0, 0.1).0, b.objective(&v0, &v0, 0.1).0);
    assert!(
        ReadGraph::build_mapped(&m, &seqs, &Policy::Threshold, Some((&id[..3], 3)), false).is_err()
    );
}

/// Guardian, 931006ea: Newton's step solves with `factorise::Cholesky`, which refuses a Hessian that is not positive
/// definite (`solve_spd` clamped the pivot to 1e-300 and stepped by the solution of another system). A row no
/// sentence reads, moved off its anchor, with no anchor weight (`lambda = 0`) and no tolerance, has a zero Hessian:
/// the row reports `Indefinite`, takes no step and is left exactly where it was. The control: the same row with an
/// anchor weight is positive definite and walks back to its anchor.
#[test]
fn an_indefinite_newton_hessian_stops_the_row_where_it_is() {
    let (m, seqs) = f1();
    // f1 with its last word replaced throughout, so that word's row has no reader
    let unread = m.v - 1;
    let seqs: Vec<Vec<usize>> = (seqs.iter())
        .map(|s| {
            s.iter()
                .map(|&w| if w == unread { unread - 1 } else { w })
                .collect()
        })
        .collect();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let j = (0..g.rows)
        .find(|&j| g.consumers(j).0.is_empty())
        .unwrap_or_else(|| panic!("a row without consumers (word {unread} is unread)"));
    let v0 = table(&m);
    let mut v = v0.clone();
    v[j * g.d] += 0.5;
    let moved = v.clone();
    let mut w = Work::default();
    let r = g.row_apply(
        j,
        &mut v,
        &v0,
        &RowOpts {
            method: Method::Newton,
            lambda: 0.0,
            max_cached: usize::MAX,
            tol: 0.0,
            max_steps: 30,
        },
        &mut w,
    );
    assert_eq!(r.status, Status::Indefinite, "{r:?}");
    assert_eq!((r.steps, r.decrease), (0, 0.0));
    assert!(
        v.iter()
            .zip(&moved)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the row is unchanged"
    );
    // control: an anchor weight makes the Hessian positive definite, and Newton returns the row to its anchor
    let mut c = moved.clone();
    let rc = g.row_apply(
        j,
        &mut c,
        &v0,
        &RowOpts {
            method: Method::Newton,
            lambda: 0.05,
            max_cached: usize::MAX,
            tol: 1e-12,
            max_steps: 30,
        },
        &mut w,
    );
    assert_eq!(rc.status, Status::Converged, "{rc:?}");
    assert!((c[j * g.d] - v0[j * g.d]).abs() < 1e-12);
}

#[path = "dependencies/panel.rs"]
mod dependency_panel;
#[test]
fn dependency_row_fit() {
    use dependency_panel::{bits, probe, Rows};
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0 = table(&m);
    let run = |o: &RowOpts| -> Result<Rows, String> {
        let mut v = v0.clone();
        let mut work = Work::default();
        let mut records = vec![];
        for j in 0..g.rows {
            let r = g.row_apply(j, &mut v, &v0, o, &mut work);
            records.extend([
                r.decrease.to_bits(),
                r.grad_norm.to_bits(),
                r.steps as u64,
                r.evals as u64,
            ]);
        }
        Ok((records, bits(&v)))
    };
    for method in [Method::Newton, Method::Lbfgs { memory: 4 }] {
        let b = RowOpts {
            method,
            lambda: 0.05,
            tol: 1e-7,
            max_steps: 4,
            max_cached: 64,
        };
        let name = |x: &str| format!("{method:?}.{x}");
        probe(
            "B4.4",
            &name("lambda"),
            &b,
            [0., 0.051, 1.],
            |x, v| x.lambda = v,
            run,
        );
        probe(
            "B4.4",
            &name("tol"),
            &b,
            [0., 1e-6, 10.],
            |x, v| x.tol = v,
            run,
        );
        probe(
            "B4.4",
            &name("max_steps"),
            &b,
            [0, 3, 8],
            |x, v| x.max_steps = v,
            run,
        );
        assert_eq!(
            probe(
                "B4.4",
                &name("max_cached"),
                &b,
                [1, 63, usize::MAX],
                |x, v| x.max_cached = v,
                run
            ),
            ["same"; 3]
        );
    }
}

#[test]
fn dependency_decoder() {
    use dependency_panel::{bits, probe, Rows};
    use qlm_wgraph::decoder::{Dataset, Feature, FitOptions, Position, Registry};
    use std::sync::atomic::{AtomicBool, Ordering};
    let run = |(o, init, cut): &(FitOptions, f64, usize)| -> Result<Rows, String> {
        let d = Dataset {
            v1: 2,
            reg: Registry::default(),
            positions: [1., 1., -1.]
                .into_iter()
                .map(|v| Position {
                    feats: vec![Feature {
                        dense: Some(vec![v, 0.]),
                        ..Default::default()
                    }],
                    y: 0,
                    bucket: 0,
                })
                .collect(),
        };
        let cancel = AtomicBool::new(*cut == 0);
        let (w, log) = d.fit_bucket(0, &[*init], o, &cancel, |p| {
            if p.iteration == *cut {
                cancel.store(true, Ordering::Relaxed)
            }
        });
        Ok((
            log.iter()
                .flat_map(|p| [p.ll_per_position, p.grad_norm, p.kkt, p.step].map(f64::to_bits))
                .collect(),
            bits(&w),
        ))
    };
    let b = (
        FitOptions {
            max_iters: 5,
            l2: 0.1,
            ..Default::default()
        },
        8.,
        usize::MAX,
    );
    probe("B4.5", "init", &b, [0., 8.1, -1.], |x, v| x.1 = v, run);
    probe("B4.5", "cancel", &b, [0, 1, 2], |x, v| x.2 = v, run);
    probe(
        "B4.5",
        "max_iters",
        &b,
        [0, 4, 1],
        |x, v| x.0.max_iters = v,
        run,
    );
    probe("B4.5", "l2", &b, [0., 0.11, 2.], |x, v| x.0.l2 = v, run);
    probe("B4.5", "tol", &b, [0., 1e-6, 1.], |x, v| x.0.tol = v, run);
    probe(
        "B4.5",
        "grad_tol",
        &b,
        [0., 1e-6, 1.],
        |x, v| x.0.grad_tol = v,
        run,
    );
    probe("B4.5", "chunk", &b, [1, 2, 3], |x, v| x.0.chunk = v, run);
    let mut constrained = b;
    constrained.0.nonneg = true;
    probe(
        "B4.5",
        "kkt_tol",
        &constrained,
        [0., 1e-6, 1.],
        |x, v| x.0.kkt_tol = v,
        run,
    );
}

#[test]
fn cache_threshold_changes_products_only_for_repeated_consumer_evaluations() {
    let (m, seqs) = f1();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let initial = table(&m);
    let row = (0..g.rows).max_by_key(|&j| g.consumers(j).0.len()).unwrap();
    let n = g.consumers(row).0.len();
    assert!(n > 4);
    for method in [Method::Newton, Method::Lbfgs { memory: 4 }] {
        let run = |max_cached| {
            let mut work = Work::default();
            let mut values = initial.clone();
            let opts = RowOpts {
                method,
                max_cached,
                max_steps: 4,
                tol: 1e-7,
                lambda: 0.05,
            };
            let r = g.row_apply(row, &mut values, &initial, &opts, &mut work);
            (
                (
                    dependency_panel::bits(&values),
                    r.decrease.to_bits(),
                    r.grad_norm.to_bits(),
                    r.steps,
                    r.evals,
                    r.status,
                ),
                work,
            )
        };
        let (estimate, cached) = run(n);
        let (other, mut uncached) = run(n - 1);
        assert_eq!(estimate, other);
        let evaluations = cached.positions / n as u64;
        assert!(evaluations > 1);
        assert_eq!(
            uncached.products - cached.products,
            2 * (evaluations - 1) * n as u64
        );
        uncached.products = cached.products;
        assert_eq!(uncached, cached);
        assert_eq!(run(n), run(usize::MAX));
    }
}

#[test]
fn decoder_chunk_boundaries_are_part_of_exact_replay() {
    use qlm_wgraph::decoder::{Dataset, Feature, FitOptions, Position, Registry};
    use std::sync::atomic::AtomicBool;
    // At weight zero the four gradients are 2^54, 1, -2^54, 1.
    // The second unit survives a left fold and disappears in paired sums.
    let large = 2f64.powi(55);
    let d = Dataset {
        v1: 2,
        reg: Registry::default(),
        positions: [large, 2., -large, 2.]
            .into_iter()
            .map(|x| Position {
                feats: vec![Feature {
                    dense: Some(vec![x, 0.]),
                    ..Default::default()
                }],
                y: 0,
                bucket: 0,
            })
            .collect(),
    };
    let run = |chunk| {
        let st = d.stats(&[0.], Some(0), chunk);
        let o = FitOptions {
            chunk,
            max_iters: 1,
            ..Default::default()
        };
        let (w, _) = d.fit_bucket(0, &[0.], &o, &AtomicBool::new(false), |_| {});
        (st.grad[0], w[0].to_bits())
    };
    let left = run(1);
    let paired = run(2);
    assert_eq!((left.0, paired.0), (1., 0.));
    assert_ne!(left.1, paired.1);
    assert_eq!(left, run(4));
    assert_eq!(left, run(1));
}
