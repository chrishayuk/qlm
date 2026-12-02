//! Contracts of the optional role block on synthetic models: a session reproduces full-prefix
//! execution bit for bit; the role columns at a position depend only on the prefix (causal); the
//! occurrence role restarts at each sentence; the static role is a table lookup; intervention with a
//! role block equals a re-run; the checkpoint section round-trips and is validated; a model
//! without the section is unchanged.

use qlm_block::*;
use qlm_format::{write, Array, Checkpoint};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

const K: usize = 5;
const DIM: usize = 4;

fn role(v: usize, kind: RoleKind, seed: u64) -> Role {
    let mut s = seed;
    let mut pos =
        |n: usize| -> Vec<f64> { (0..n).map(|_| bench_data::lcg(&mut s) + 0.6).collect() };
    let norm = |mut x: Vec<f64>, cols: usize| {
        for row in x.chunks_mut(cols) {
            let z: f64 = row.iter().sum();
            row.iter_mut().for_each(|a| *a /= z);
        }
        x
    };
    let pi = norm(pos(K), K);
    let a = norm(pos(K * K), K);
    let e = norm(pos(K * (v + 1)), v + 1);
    let p: Vec<f64> = pos(K * DIM).iter().map(|x| 3.0 * (x - 0.6)).collect();
    let mu = pos(DIM).iter().map(|x| x - 0.6).collect();
    let table = (kind == RoleKind::Static).then(|| {
        let mut t = norm(pos((v + 2) * K), K);
        for x in &mut t[(v + 1) * K..] {
            *x = 0.0; // START: the zero role
        }
        t
    });
    Role {
        kind,
        hmm: Hmm::new(K, v + 1, pi, a, e),
        dim: DIM,
        p,
        mu,
        scl: 1.7,
        table,
    }
}

fn with_role(memory: bool, kind: RoleKind, seed: u64) -> Model {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, memory, seed);
    let r = role(m.v, kind, seed + 100);
    let din = m.readout.din + DIM;
    let mut s = seed + 7;
    m.readout = Readout {
        din,
        v1: m.v + 1,
        w: (0..(din + 1) * (m.v + 1))
            .map(|_| bench_data::lcg(&mut s))
            .collect(),
    };
    m.role = Some(r);
    m
}

/// The forward posterior after `ids`, from pi (the reference: v5/hmm.py's recursion).
fn posterior(r: &Role, ids: &[usize]) -> Vec<f64> {
    let mut pred = r.hmm.pi.clone();
    let mut post = vec![0.0; r.hmm.k];
    for &y in ids {
        let z: f64 = (0..r.hmm.k)
            .map(|s| pred[s] * r.hmm.e[s * r.hmm.v1 + y])
            .sum();
        post = (0..r.hmm.k)
            .map(|s| pred[s] * r.hmm.e[s * r.hmm.v1 + y] / z)
            .collect();
        pred = (0..r.hmm.k)
            .map(|j| {
                (0..r.hmm.k)
                    .map(|i| post[i] * r.hmm.a[i * r.hmm.k + j])
                    .sum()
            })
            .collect();
    }
    post
}

#[test]
fn a_session_reproduces_full_prefix_execution_with_roles() {
    for kind in [RoleKind::Occurrence, RoleKind::Static] {
        for memory in [false, true] {
            let m = with_role(memory, kind, 11);
            let seq = bench_data::sentence(22, m.v, 5);
            let tr = m.run(&seq, &Policy::Threshold);
            assert_eq!(tr.x.len(), seq.len() * m.width());
            let fast = m.execute(&seq, &Policy::Threshold, Mode::Fast);
            assert_eq!(fast.logp, tr.logp);
            let mut s = Session::new(&m, Policy::Threshold).unwrap();
            for (t, &tok) in seq.iter().enumerate() {
                let lp = s.push(tok);
                assert_eq!(lp, tr.logp[t], "{kind:?} memory {memory} at {t}");
            }
        }
    }
}

#[test]
fn the_occurrence_role_is_the_causal_forward_posterior() {
    let m = with_role(false, RoleKind::Occurrence, 3);
    let r = m.role.as_ref().unwrap();
    let seq = bench_data::sentence(18, m.v, 9);
    let g = m.role_features(&seq, seq.len());
    let dd = m.width();
    let tr = m.run(&seq, &Policy::Threshold);
    for t in 0..seq.len() {
        // from-scratch posterior over the prefix (zero at t = 0), projected, centred, scaled
        let u = if t == 0 {
            vec![0.0; K]
        } else {
            posterior(r, &seq[..t])
        };
        for c in 0..DIM {
            let z: f64 = (0..K).map(|s| u[s] * r.p[s * DIM + c]).sum();
            let want = (z - r.mu[c]) * r.scl;
            assert!(
                (g[t][c] - want).abs() < 1e-12,
                "t {t}: {} vs {want}",
                g[t][c]
            );
            assert_eq!(tr.x[t * dd + dd - DIM + c], g[t][c]);
        }
    }
    // causal: a truncated sentence's states equal the full sentence's at every kept position
    for cut in [1, 2, 7, 17] {
        let tt = m.run(&seq[..cut], &Policy::Threshold);
        assert_eq!(tt.x[..], tr.x[..cut * dd]);
    }
    // the role restarts at each sentence: a fresh session on the suffix sees START's zero role
    let mut s = Session::new(&m, Policy::Threshold).unwrap();
    let first = s.next_logits().0;
    s.push(seq[0]);
    let mut s2 = Session::new(&m, Policy::Threshold).unwrap();
    assert_eq!(s2.next_logits().0, first);
    s2.push(seq[0]);
    assert_eq!(s2.next_logits().0, s.next_logits().0);
}

#[test]
fn the_static_role_is_a_table_lookup() {
    let m = with_role(false, RoleKind::Static, 4);
    let r = m.role.as_ref().unwrap();
    let seq = bench_data::sentence(12, m.v, 2);
    let g = m.role_features(&seq, seq.len());
    for t in 0..seq.len() {
        let cur = if t == 0 { m.start() } else { seq[t - 1] };
        let u = &r.table.as_ref().unwrap()[cur * K..(cur + 1) * K];
        for c in 0..DIM {
            let z: f64 = (0..K).map(|s| u[s] * r.p[s * DIM + c]).sum();
            assert!((g[t][c] - (z - r.mu[c]) * r.scl).abs() < 1e-12);
        }
        // the same word gives the same role wherever it occurs
        for u2 in 1..seq.len() {
            if seq[u2 - 1] == cur && t > 0 {
                assert_eq!(g[u2], g[t]);
            }
        }
    }
    assert!(g[0].iter().zip(&r.mu).all(|(x, mu)| *x == -mu * r.scl));
}

#[test]
fn intervention_with_a_role_block_equals_a_rerun() {
    let m = with_role(true, RoleKind::Occurrence, 8);
    let seq = bench_data::sentence(25, m.v, 6);
    let tr = m.run(&seq, &Policy::Threshold);
    let col: Vec<f64> = (0..m.width() + 1).map(|i| 0.01 * i as f64).collect();
    let rep = m.intervene(
        &tr,
        &[Intervention::DecoderColumn {
            class: 3,
            column: col.clone(),
        }],
    );
    let mut m2 = m.clone();
    m2.readout.set_column(3, &col);
    let full = m2.run(&seq, &Policy::Threshold);
    for (a, b) in rep.logp.iter().zip(&full.logp) {
        assert!((a - b).abs() < 1e-12);
    }
    // a slot replacement: the delta path pads the (unchanged) role columns
    let free = |t: usize| (0..t - 1).find(|j| tr.routes[t].iter().all(|s| s.node != *j));
    let t = (5..seq.len())
        .find(|&t| !tr.routes[t].is_empty() && free(t).is_some())
        .unwrap();
    let node = free(t).unwrap();
    let rep = m.intervene(
        &tr,
        &[Intervention::ReplaceSlot {
            pos: t,
            slot: 0,
            node,
        }],
    );
    let mut routes = tr.routes.clone();
    routes[t][0].node = node;
    let full = m.run(&seq, &Policy::Explicit(routes));
    for (a, b) in rep.logp.iter().zip(&full.logp) {
        assert!((a - b).abs() < 1e-10, "{a} vs {b}");
    }
    let (nodes, lps) = m.slot_alternatives(&tr, t, 0);
    let i = nodes.iter().position(|&j| j == node).unwrap();
    assert!((lps[i] - full.logp[t]).abs() < 1e-10);
}

fn checkpoint(
    dir: &std::path::Path,
    m: &Model,
    kind: Option<&str>,
    drop: Option<&str>,
) -> std::path::PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let d = m.d();
    let mut ar = BTreeMap::new();
    ar.insert("ein".into(), Array::new(vec![m.v + 2, d], data.clone()));
    ar.insert(
        "eq1".into(),
        Array::new(vec![m.v + 2, m.address.q1], m.address.eq1.clone()),
    );
    ar.insert(
        "m".into(),
        Array::new(vec![m.address.q1, m.address.q1], m.relevance.m.clone()),
    );
    ar.insert("bb".into(), Array::new(vec![4], m.relevance.bb.to_vec()));
    ar.insert(
        "w".into(),
        Array::new(vec![m.width() + 1, m.v1()], m.readout.w.clone()),
    );
    let mut cfg = serde_json::json!({"arm": "F1", "d": d, "dq": m.address.q1 - 1, "top": 4, "bands": [1, 3, 7], "soft": 4, "use_att": true, "use_ffn": false});
    if let Some(r) = &m.role {
        cfg["role"] = serde_json::json!({"kind": kind.unwrap_or(r.kind.name()), "dim": r.dim, "states": r.hmm.k});
        ar.insert(
            "role_pi".into(),
            Array::new(vec![r.hmm.k], r.hmm.pi.clone()),
        );
        ar.insert(
            "role_a".into(),
            Array::new(vec![r.hmm.k, r.hmm.k], r.hmm.a.clone()),
        );
        ar.insert(
            "role_e".into(),
            Array::new(vec![r.hmm.k, r.hmm.v1], r.hmm.e.clone()),
        );
        ar.insert(
            "role_p".into(),
            Array::new(vec![r.hmm.k, r.dim], r.p.clone()),
        );
        ar.insert("role_mu".into(), Array::new(vec![r.dim], r.mu.clone()));
        ar.insert("role_scl".into(), Array::new(vec![1], vec![r.scl]));
        if let Some(t) = &r.table {
            ar.insert(
                "role_table".into(),
                Array::new(vec![m.v + 2, r.hmm.k], t.clone()),
            );
        }
    }
    if let Some(name) = drop {
        if name == "config" {
            cfg.as_object_mut().unwrap().remove("role");
        } else {
            ar.remove(name);
        }
    }
    let vocab: Vec<String> = (0..m.v).map(|i| format!("w{i}")).collect();
    let out = dir.join(format!("ck-{}", N.fetch_add(1, Ordering::SeqCst)));
    write(
        &out,
        &ar,
        &vocab,
        cfg,
        serde_json::json!({}),
        serde_json::json!({}),
        "test",
    )
    .unwrap();
    out
}

#[test]
fn the_role_section_round_trips_and_is_validated() {
    let dir = std::env::temp_dir().join(format!("qlm-role-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let load = |p: std::path::PathBuf| Model::from_checkpoint(&Checkpoint::open(p).unwrap());
    let seq = bench_data::sentence(15, bench_data::Sizes::SMALL.v, 1);
    for kind in [RoleKind::Occurrence, RoleKind::Static] {
        let m = with_role(false, kind, 21);
        let got = load(checkpoint(&dir, &m, None, None)).unwrap();
        assert_eq!(got.role.as_ref().unwrap().kind, kind);
        assert_eq!(
            got.run(&seq, &Policy::Threshold).logp,
            m.run(&seq, &Policy::Threshold).logp
        );
    }
    // no section: no role, the base width, unchanged results
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let got = load(checkpoint(&dir, &base, None, None)).unwrap();
    assert!(got.role.is_none());
    assert_eq!(got.width(), 2 * base.d());
    assert_eq!(
        got.run(&seq, &Policy::Threshold).logp,
        base.run(&seq, &Policy::Threshold).logp
    );
    let m = with_role(false, RoleKind::Static, 21);
    let err = |kind: Option<&str>, drop: Option<&str>| {
        load(checkpoint(&dir, &m, kind, drop))
            .unwrap_err()
            .to_string()
    };
    assert!(err(None, Some("role_table")).contains("role_table"));
    assert!(err(None, Some("config")).contains("role arrays without config.role"));
    assert!(err(Some("dynamic"), None).contains("occurrence or static"));
    let _ = std::fs::remove_dir_all(&dir);
}
