//! Read-parameter credit (`Model::read_grads`): for a loss linear in the reads, L = Σ_t c_t · r_t,
//! the gradient equals finite differences of the model's own execution for every parameter group
//! (primary values, primary context, each head's values and context), with and without role
//! blocks; refusals for malformed credit.

mod common;

use common::roles::with_roles;
use qlm_block::bench_data::{self, lcg};
use qlm_block::*;

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

fn rich(base: &Model) -> Model {
    let (rows, d) = (base.embed.rows(), base.d());
    let mut m = base
        .clone()
        .with_values(Embeddings::dense(d, rand(rows * d, 0.5, 3)));
    let din = m.first_pass_width();
    m.context = Some(ContextValue::new(din, d, rand(din * d, 0.2, 5)).unwrap());
    for (k, ctx) in [(7u64, true), (9, false)] {
        let mut relevance = m.relevance.clone();
        relevance.bb[1] += 3.0;
        m.heads.push(Head {
            relevance,
            attention: AttentionConfig {
                candidates: Candidates::default(),
                selection: Selection::All,
                weighting: Weighting::Softmax { temp: 1.0 },
            },
            values: Embeddings::dense(d, rand(rows * d, 0.5, k)),
            context: ctx.then(|| ContextValue::new(din, d, rand(din * d, 0.2, k + 1)).unwrap()),
        });
    }
    m
}

fn seqs(v: usize) -> Vec<Vec<usize>> {
    (0..4)
        .map(|k| {
            let mut s = bench_data::sentence(6 + 3 * k, v, 50 + k as u64);
            s[4] = s[1];
            s
        })
        .collect()
}

fn loss(m: &Model, seqs: &[Vec<usize>], c: &[f64]) -> f64 {
    let d = m.d();
    let mut off = 0;
    let mut l = 0.0;
    for s in seqs {
        let tr = m.run(s, &Policy::Threshold);
        for (t, r) in tr.r.iter().enumerate() {
            l += r
                .iter()
                .zip(&c[(off + t) * d..(off + t + 1) * d])
                .map(|(a, b)| a * b)
                .sum::<f64>();
        }
        off += s.len();
    }
    l
}

fn dense(e: &Embeddings) -> Vec<f64> {
    (0..e.rows()).flat_map(|r| e.row(r)).collect()
}

#[test]
fn read_gradients_equal_finite_differences_of_execution() {
    for base in [
        bench_data::model(bench_data::Sizes::SMALL, false, 21),
        with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4),
    ] {
        let m = rich(&base);
        let ss = seqs(m.v);
        let d = m.d();
        let n: usize = ss.iter().map(Vec::len).sum();
        let c = rand(n * d, 1.0, 77);
        let g = m.read_grads(&ss, &c).unwrap();
        // the tokens actually read, so the checked entries carry gradient
        let toks: Vec<usize> = ss
            .iter()
            .flatten()
            .copied()
            .filter(|&t| t < m.v)
            .take(4)
            .collect();
        let eps = 1e-3;
        let mut worst = 0.0f64;
        let mut check = |analytic: f64, plus: Model, minus: Model| {
            let num = (loss(&plus, &ss, &c) - loss(&minus, &ss, &c)) / (2.0 * eps);
            worst = worst.max((num - analytic).abs() / (1e-9 + num.abs() + analytic.abs()));
        };
        for &tok in &toks {
            for k in [0, d / 2, d - 1] {
                let i = tok * d + k;
                let bump = |s: f64| {
                    let mut v = dense(m.value_table());
                    v[i] += s;
                    m.clone().with_values(Embeddings::dense(d, v))
                };
                check(g.values[i], bump(eps), bump(-eps));
                for h in 0..m.heads.len() {
                    let bump = |s: f64| {
                        let mut mm = m.clone();
                        let mut v = dense(&mm.heads[h].values);
                        v[i] += s;
                        mm.heads[h].values = Embeddings::dense(d, v);
                        mm
                    };
                    check(g.heads[h].0[i], bump(eps), bump(-eps));
                }
            }
        }
        let din = m.first_pass_width();
        for i in [0, d + 1, din * d / 2, din * d - 1] {
            let bump = |s: f64| {
                let mut mm = m.clone();
                mm.context.as_mut().unwrap().u[i] += s;
                mm
            };
            check(g.context.as_ref().unwrap()[i], bump(eps), bump(-eps));
            let bump = |s: f64| {
                let mut mm = m.clone();
                mm.heads[0].context.as_mut().unwrap().u[i] += s;
                mm
            };
            check(g.heads[0].1.as_ref().unwrap()[i], bump(eps), bump(-eps));
        }
        assert!(g.heads[1].1.is_none());
        assert!(worst < 1e-8, "worst relative difference {worst}");
        assert!(g.values.iter().any(|&x| x != 0.0));
    }
}

#[test]
fn single_read_models_get_the_value_table_gradient_only() {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let ss = seqs(m.v);
    let n: usize = ss.iter().map(Vec::len).sum();
    let c = rand(n * m.d(), 1.0, 7);
    let g = m.read_grads(&ss, &c).unwrap();
    assert!(g.context.is_none() && g.heads.is_empty());
    // deterministic
    assert_eq!(g, m.read_grads(&ss, &c).unwrap());
}

#[test]
fn malformed_credit_is_refused() {
    let m = rich(&bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let ss = seqs(m.v);
    let n: usize = ss.iter().map(Vec::len).sum();
    assert!(m.read_grads(&ss, &vec![0.0; n * m.d() - 1]).is_err());
    let mut c = vec![0.0; n * m.d()];
    c[3] = f64::NAN;
    assert!(m.read_grads(&ss, &c).is_err());
}
