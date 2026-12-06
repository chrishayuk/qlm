//! Read plans (`Model::read_plan`, `ReadPlan`): the compiled, frozen parts of execution reused by
//! fits of the read parameters. Contract:
//! - states and read credit equal uncached execution (`run`, `read_grads`) bit for bit, before
//!   and after the fitted parameters (value tables, context maps, head values) change;
//! - a plan compiled without context maps serves a model that adds one;
//! - every dependency change (addressing, relevance, attention rule, heads, embedding, role
//!   blocks) is refused; memory models are refused;
//! - memory is reported and additive over chunks; compilation is deterministic.

mod common;

use common::roles::with_roles;
use qlm_block::bench_data::{self, lcg};
use qlm_block::*;

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

fn head(m: &Model, seed: u64, ctx: bool) -> Head {
    let (rows, d, din) = (m.embed.rows(), m.d(), m.first_pass_width());
    let mut relevance = m.relevance.clone();
    relevance.bb[1] += 3.0;
    Head {
        relevance,
        attention: AttentionConfig {
            candidates: Candidates::default(),
            selection: Selection::All,
            weighting: Weighting::Softmax { temp: 1.0 },
        },
        values: Embeddings::dense(d, rand(rows * d, 0.5, seed)),
        context: ctx.then(|| ContextValue::new(din, d, rand(din * d, 0.2, seed + 1)).unwrap()),
    }
}

fn rich(base: &Model) -> Model {
    let (rows, d, din) = (base.embed.rows(), base.d(), base.first_pass_width());
    let mut m = base
        .clone()
        .with_values(Embeddings::dense(d, rand(rows * d, 0.5, 3)));
    m.context = Some(ContextValue::new(din, d, rand(din * d, 0.2, 5)).unwrap());
    m.heads = vec![head(&m, 7, true), head(&m, 9, false)];
    m
}

fn bases() -> Vec<Model> {
    vec![
        bench_data::model(bench_data::Sizes::SMALL, false, 21),
        with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4),
    ]
}

fn seqs(v: usize) -> Vec<Vec<usize>> {
    (0..5)
        .map(|k| {
            let mut s = bench_data::sentence(4 + 3 * k, v, 60 + k as u64);
            if s.len() > 4 {
                s[3] = s[1];
            }
            s
        })
        .collect()
}

fn executed(m: &Model, ss: &[Vec<usize>]) -> Vec<f64> {
    ss.iter()
        .flat_map(|s| m.run(s, &Policy::Threshold).x)
        .collect()
}

/// The fitted parameters changed: new primary values, context and head tables.
fn refitted(m: &Model, seed: u64) -> Model {
    let (rows, d, din) = (m.embed.rows(), m.d(), m.first_pass_width());
    let mut o = m
        .clone()
        .with_values(Embeddings::dense(d, rand(rows * d, 0.5, seed)));
    o.context = Some(ContextValue::new(din, d, rand(din * d, 0.2, seed + 1)).unwrap());
    for (i, h) in o.heads.iter_mut().enumerate() {
        h.values = Embeddings::dense(d, rand(rows * d, 0.5, seed + 2 + i as u64));
    }
    o
}

#[test]
fn states_and_credit_equal_execution_bit_for_bit() {
    for base in bases() {
        let m = rich(&base);
        let ss = seqs(m.v);
        let plan = m.read_plan(&ss).unwrap();
        for mm in [m.clone(), refitted(&m, 100), refitted(&m, 200)] {
            assert_eq!(plan.states(&mm).unwrap(), executed(&mm, &ss));
            let n = plan.positions();
            let g = rand(n * mm.d(), 1.0, 9);
            assert_eq!(
                plan.grads(&mm, &g).unwrap(),
                mm.read_grads(&ss, &g).unwrap()
            );
        }
        assert_eq!(plan.targets(), ss.concat());
    }
}

#[test]
fn a_plan_without_context_serves_a_model_that_adds_one() {
    for base in bases() {
        let ss = seqs(base.v);
        let plan = base.read_plan(&ss).unwrap();
        assert_eq!(plan.states(&base).unwrap(), executed(&base, &ss));
        let (d, din) = (base.d(), base.first_pass_width());
        let mut c = base.clone();
        c.context = Some(ContextValue::new(din, d, rand(din * d, 0.2, 11)).unwrap());
        assert_eq!(plan.states(&c).unwrap(), executed(&c, &ss));
    }
}

#[test]
fn dependency_changes_are_refused() {
    let base = with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4);
    let m = rich(&base);
    let ss = seqs(m.v);
    let plan = m.read_plan(&ss).unwrap();
    let mut changed: Vec<(&str, Model)> = Vec::new();
    let mut a = m.clone();
    a.relevance.bb[0] += 0.5;
    changed.push(("primary relevance", a));
    let mut a = m.clone();
    a.attention.weighting = Weighting::Uniform;
    changed.push(("attention rule", a));
    let mut a = m.clone();
    a.address.eq1[3] += 0.1;
    changed.push(("addressing vectors", a));
    let mut a = m.clone();
    a.address.bands[1] += 1;
    changed.push(("bands", a));
    let mut a = m.clone();
    a.heads[1].relevance.m[0] += 0.1;
    changed.push(("a head's relevance", a));
    let mut a = m.clone();
    a.heads.pop();
    changed.push(("the number of heads", a));
    let mut a = m.clone();
    let (rows, d) = (a.embed.rows(), a.d());
    let mut e: Vec<f64> = (0..rows).flat_map(|r| a.embed.row(r)).collect();
    e[5] += 0.1;
    a.embed = Embeddings::dense(d, e);
    changed.push(("embedding", a));
    let mut a = m.clone();
    a.roles.pop();
    changed.push(("role blocks", a));
    for (what, a) in changed {
        assert!(plan.states(&a).is_err(), "{what}: states refused");
        let g = vec![0.0; plan.positions() * a.d()];
        assert!(plan.grads(&a, &g).is_err(), "{what}: grads refused");
    }
    // fitted parameters and the readout do not invalidate it
    let mut ok = refitted(&m, 300);
    ok.readout.w[7] += 1.0;
    assert!(plan.states(&ok).is_ok());
}

#[test]
fn memory_is_reported_additive_and_compilation_deterministic() {
    let m = rich(&bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let ss = seqs(m.v);
    let (a, b, all) = (
        m.read_plan(&ss[..2]).unwrap(),
        m.read_plan(&ss[2..]).unwrap(),
        m.read_plan(&ss).unwrap(),
    );
    assert!(all.bytes() > 0);
    assert_eq!(a.bytes() + b.bytes(), all.bytes());
    let again = m.read_plan(&ss).unwrap();
    assert_eq!(again.states(&m).unwrap(), all.states(&m).unwrap());
    assert_eq!(again.fingerprint(), all.fingerprint());
    // chunked plans give the same states as one plan
    let mut chunked = a.states(&m).unwrap();
    chunked.extend(b.states(&m).unwrap());
    assert_eq!(chunked, all.states(&m).unwrap());
}

#[test]
fn refusals() {
    let mem = bench_data::model(bench_data::Sizes::SMALL, true, 21);
    assert!(mem.read_plan(&seqs(mem.v)).is_err(), "memory models");
    let m = rich(&bench_data::model(bench_data::Sizes::SMALL, false, 21));
    assert!(
        m.read_plan(&[vec![m.v + 1]]).is_err(),
        "a token out of range"
    );
    let ss = seqs(m.v);
    let plan = m.read_plan(&ss).unwrap();
    assert!(
        plan.grads(&m, &[0.0]).is_err(),
        "credit of the wrong length"
    );
    let mut g = vec![0.0; plan.positions() * m.d()];
    g[0] = f64::INFINITY;
    assert!(plan.grads(&m, &g).is_err(), "non-finite credit");
}

#[test]
fn credit_is_independent_of_the_thread_count_and_bounded() {
    // more sentences than summation parts, so parts hold several sentences each
    let m = rich(&bases()[0]);
    let ss: Vec<Vec<usize>> = (0..100)
        .map(|k| bench_data::sentence(3 + k % 7, m.v, 500 + k as u64))
        .collect();
    let n: usize = ss.iter().map(Vec::len).sum();
    let g = rand(n * m.d(), 1.0, 77);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let plan = m.read_plan(&ss).unwrap();
            (plan.grads(&m, &g).unwrap(), m.read_grads(&ss, &g).unwrap())
        })
    };
    let (p1, r1) = run(1);
    let (p4, r4) = run(4);
    assert_eq!(p1, p4, "plan credit depends on the thread count");
    assert_eq!(r1, r4, "uncached credit depends on the thread count");
    assert_eq!(p1, r1, "plan and uncached credit differ");
}
