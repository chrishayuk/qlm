//! Contracts of the optional role blocks on synthetic models: a session reproduces full-prefix
//! execution bit for bit (one block of each kind, and two blocks); the role columns at a position
//! depend only on the prefix (causal); the occurrence role restarts at each sentence; the static
//! role is a table lookup; the attended role is the table read through the position's route
//! (START slots included); intervention with role blocks equals a re-run (an attended block
//! follows a changed route); the legacy `role` section and the `roles` list round-trip and are
//! validated; a model without either is unchanged.

use qlm_block::*;
use qlm_format::{write, Array, Checkpoint};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

mod common;
use common::roles::{with_roles, DIM, K};

fn with_role(memory: bool, kind: RoleKind, seed: u64) -> Model {
    with_roles(memory, &[kind], seed)
}

/// The forward posterior after `ids`, from pi (the reference: v5/hmm.py's recursion).
fn posterior(r: &Role, ids: &[usize]) -> Vec<f64> {
    let h = r.hmm.as_ref().unwrap();
    let mut pred = h.pi.clone();
    let mut post = vec![0.0; h.k];
    for &y in ids {
        let z: f64 = (0..h.k).map(|s| pred[s] * h.e[s * h.v1 + y]).sum();
        post = (0..h.k).map(|s| pred[s] * h.e[s * h.v1 + y] / z).collect();
        pred = (0..h.k)
            .map(|j| (0..h.k).map(|i| post[i] * h.a[i * h.k + j]).sum())
            .collect();
    }
    post
}

/// (u P - mu) * scl, the reference projection.
fn project(r: &Role, u: &[f64]) -> Vec<f64> {
    (0..DIM)
        .map(|c| {
            let z: f64 = (0..K).map(|s| u[s] * r.p[s * DIM + c]).sum();
            (z - r.mu[c]) * r.scl
        })
        .collect()
}

/// The attended reference: u = Σ_slot weight · T[token at slot].
fn attended_u(r: &Role, seq: &[usize], route: &Route, start: usize) -> Vec<f64> {
    let t = r.table.as_ref().unwrap();
    let mut u = vec![0.0; K];
    for s in route {
        let y = node_token(seq, s.node, start);
        for c in 0..K {
            u[c] += s.weight * t[y * K + c];
        }
    }
    u
}

/// A session's log-probabilities and next-token logits equal the full run's, bit for bit.
fn session_matches_full(m: &Model, seq: &[usize], policy: Policy, what: &str) {
    let tr = m.run(seq, &policy);
    assert_eq!(tr.x.len(), seq.len() * m.width());
    let fast = m.execute(seq, &policy, Mode::Fast);
    assert_eq!(fast.logp, tr.logp, "{what}: fast");
    let dd = m.width();
    let mut s = Session::new(m, policy.clone(), seq.len()).unwrap();
    for (t, &tok) in seq.iter().enumerate() {
        // the session's state row decodes to exactly the full run's logits
        assert_eq!(
            s.next_logits().0,
            m.readout.logits(&tr.x[t * dd..(t + 1) * dd], 1),
            "{what}: logits at {t}"
        );
        let lp = s.push(tok);
        assert_eq!(lp, tr.logp[t], "{what}: at {t}");
    }
    // the role columns of the full run are the model's role features under the same policy
    let g = m.role_features(seq, seq.len(), &policy);
    let rw = m.role_width();
    for t in 0..seq.len() {
        assert_eq!(
            &tr.x[(t + 1) * dd - rw..(t + 1) * dd],
            &g[t][..],
            "{what}: g at {t}"
        );
    }
}

#[test]
fn a_session_reproduces_full_prefix_execution_with_roles() {
    for kind in [RoleKind::Occurrence, RoleKind::Static, RoleKind::Attended] {
        for memory in [false, true] {
            let m = with_role(memory, kind, 11);
            let seq = bench_data::sentence(22, m.v, 5);
            session_matches_full(
                &m,
                &seq,
                Policy::Threshold,
                &format!("{kind:?} memory {memory}"),
            );
        }
    }
}

#[test]
fn a_session_reproduces_full_execution_with_two_role_blocks() {
    let kinds = [RoleKind::Occurrence, RoleKind::Attended];
    for memory in [false, true] {
        let m = with_roles(memory, &kinds, 31);
        assert_eq!(m.width(), m.d() * m.arm.blocks() + 2 * DIM);
        for (i, seq) in [
            bench_data::sentence(26, m.v, 3),
            bench_data::sentence(9, m.v, 4),
        ]
        .iter()
        .enumerate()
        {
            session_matches_full(
                &m,
                seq,
                Policy::Threshold,
                &format!("H1+K4 memory {memory} #{i}"),
            );
            // another policy's routes: the attended block follows them in both paths
            let rank = Relevance {
                bb: [0.3, -0.1, 0.2, 0.0],
                ..m.relevance.clone()
            };
            session_matches_full(
                &m,
                seq,
                Policy::Matched(rank),
                &format!("H1+K4 matched #{i}"),
            );
        }
    }
    // the state is [e; r; g_occurrence; g_attended], each block's columns its own feature
    let m = with_roles(false, &kinds, 32);
    let seq = bench_data::sentence(20, m.v, 8);
    let tr = m.run(&seq, &Policy::Threshold);
    let dd = m.width();
    for t in 0..seq.len() {
        let g = &tr.x[(t + 1) * dd - 2 * DIM..(t + 1) * dd];
        let u0 = if t == 0 {
            vec![0.0; K]
        } else {
            posterior(&m.roles[0], &seq[..t])
        };
        let u1 = attended_u(&m.roles[1], &seq, &tr.routes[t], m.start());
        for (c, (a, b)) in project(&m.roles[0], &u0)
            .iter()
            .chain(&project(&m.roles[1], &u1))
            .zip(g)
            .enumerate()
        {
            assert!((a - b).abs() < 1e-12, "t {t} column {c}: {a} vs {b}");
        }
    }
}

#[test]
fn the_occurrence_role_is_the_causal_forward_posterior() {
    let m = with_role(false, RoleKind::Occurrence, 3);
    let r = &m.roles[0];
    let seq = bench_data::sentence(18, m.v, 9);
    let g = m.role_features(&seq, seq.len(), &Policy::Threshold);
    let dd = m.width();
    let tr = m.run(&seq, &Policy::Threshold);
    for t in 0..seq.len() {
        // from-scratch posterior over the prefix (zero at t = 0), projected, centred, scaled
        let u = if t == 0 {
            vec![0.0; K]
        } else {
            posterior(r, &seq[..t])
        };
        let want = project(r, &u);
        for c in 0..DIM {
            assert!(
                (g[t][c] - want[c]).abs() < 1e-12,
                "t {t}: {} vs {}",
                g[t][c],
                want[c]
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
    let mut s = Session::new(&m, Policy::Threshold, seq.len()).unwrap();
    let first = s.next_logits().0;
    s.push(seq[0]);
    let mut s2 = Session::new(&m, Policy::Threshold, seq.len()).unwrap();
    assert_eq!(s2.next_logits().0, first);
    s2.push(seq[0]);
    assert_eq!(s2.next_logits().0, s.next_logits().0);
}

#[test]
fn the_static_role_is_a_table_lookup() {
    let m = with_role(false, RoleKind::Static, 4);
    let r = &m.roles[0];
    let seq = bench_data::sentence(12, m.v, 2);
    let g = m.role_features(&seq, seq.len(), &Policy::Threshold);
    for t in 0..seq.len() {
        let cur = if t == 0 { m.start() } else { seq[t - 1] };
        let u = &r.table.as_ref().unwrap()[cur * K..(cur + 1) * K];
        let want = project(r, u);
        for c in 0..DIM {
            assert!((g[t][c] - want[c]).abs() < 1e-12);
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
fn the_attended_role_is_the_table_read_through_the_route() {
    for start_slot in [false, true] {
        let mut m = with_role(false, RoleKind::Attended, 5);
        // every candidate read (softmax over all), so START, when a candidate, is in every route
        m.attention = AttentionConfig {
            candidates: Candidates {
                start: start_slot,
                ..Candidates::default()
            },
            selection: Selection::All,
            weighting: Weighting::Softmax { temp: 1.0 },
        };
        let r = &m.roles[0];
        let seq = bench_data::sentence(24, m.v, 3);
        let tr = m.run(&seq, &Policy::Threshold);
        let g = m.role_features(&seq, seq.len(), &Policy::Threshold);
        let mut start_reads = 0;
        for t in 0..seq.len() {
            let route = &tr.routes[t];
            start_reads += route.iter().filter(|s| s.node == START_NODE).count();
            // the slots are the read's: the read is Σ weight · e(token at slot) over them
            let mut read = vec![0.0; m.d()];
            for s in route {
                let y = node_token(&seq, s.node, m.start());
                for (o, e) in read.iter_mut().zip(m.embed.row(y)) {
                    *o += s.weight * e;
                }
            }
            for (a, b) in read.iter().zip(&tr.r[t]) {
                assert!((a - b).abs() < 1e-12);
            }
            let want = project(r, &attended_u(r, &seq, route, m.start()));
            for c in 0..DIM {
                assert!(
                    (g[t][c] - want[c]).abs() < 1e-12,
                    "t {t}: {} vs {}",
                    g[t][c],
                    want[c]
                );
            }
            if route.is_empty() {
                // no read: u = 0
                assert!(g[t].iter().zip(&r.mu).all(|(x, mu)| *x == -mu * r.scl));
            }
        }
        assert!(tr.routes[0].is_empty());
        // with START a candidate, START slots occur and read the zero START row
        assert_eq!(start_reads > 0, start_slot, "START slots: {start_reads}");
    }
    // a different route changes the attended columns; the occurrence columns do not see it
    let m = with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 6);
    let seq = bench_data::sentence(20, m.v, 2);
    let tr = m.run(&seq, &Policy::Threshold);
    let t = (3..seq.len()).find(|&t| !tr.routes[t].is_empty()).unwrap();
    let mut routes = tr.routes.clone();
    routes[t] = vec![Slot {
        node: 0,
        weight: 0.5,
    }];
    let alt = m.run(&seq, &Policy::Explicit(routes));
    let dd = m.width();
    let (a, b) = (&tr.x[t * dd..(t + 1) * dd], &alt.x[t * dd..(t + 1) * dd]);
    assert_eq!(a[dd - 2 * DIM..dd - DIM], b[dd - 2 * DIM..dd - DIM]);
    assert_ne!(a[dd - DIM..], b[dd - DIM..]);
}

#[test]
fn two_role_blocks_are_causal() {
    let m = with_roles(true, &[RoleKind::Occurrence, RoleKind::Attended], 9);
    let seq = bench_data::sentence(21, m.v, 7);
    let tr = m.run(&seq, &Policy::Threshold);
    let dd = m.width();
    for cut in [1, 2, 5, 13, 20] {
        let tt = m.run(&seq[..cut], &Policy::Threshold);
        assert_eq!(tt.x[..], tr.x[..cut * dd], "cut {cut}");
    }
}

#[test]
fn intervention_with_a_role_block_equals_a_rerun() {
    for kinds in [
        &[RoleKind::Occurrence][..],
        &[RoleKind::Occurrence, RoleKind::Attended][..],
    ] {
        let m = with_roles(true, kinds, 8);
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
        // a slot replacement: the delta path carries the role columns' change (zero unless a
        // block reads the route)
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
        let full = m.run(&seq, &Policy::Explicit(routes.clone()));
        for (a, b) in rep.logp.iter().zip(&full.logp) {
            assert!((a - b).abs() < 1e-10, "{kinds:?}: {a} vs {b}");
        }
        let (nodes, lps) = m.slot_alternatives(&tr, t, 0);
        let i = nodes.iter().position(|&j| j == node).unwrap();
        assert!((lps[i] - full.logp[t]).abs() < 1e-10);
        // a slot weight and a changed decoder together (the full re-decode path)
        let rep = m.intervene(
            &tr,
            &[
                Intervention::SetSlotWeight {
                    pos: t,
                    slot: 0,
                    weight: 0.9,
                },
                Intervention::DecoderColumn {
                    class: 3,
                    column: col.clone(),
                },
            ],
        );
        let mut routes = tr.routes.clone();
        routes[t][0].weight = 0.9;
        let full = m2.run(&seq, &Policy::Explicit(routes));
        for (a, b) in rep.logp.iter().zip(&full.logp) {
            assert!((a - b).abs() < 1e-10, "{kinds:?}: {a} vs {b}");
        }
    }
}

/// Which role section a test checkpoint carries.
#[derive(Clone, Copy)]
enum Section {
    Legacy,
    List,
}

/// Block i's prefix in the `roles` list format.
fn prefix(i: usize) -> String {
    format!("g{i}")
}

/// Write `m` as a checkpoint with its role blocks in `section`, after `edit` changes the config
/// or arrays.
fn checkpoint(
    dir: &std::path::Path,
    m: &Model,
    section: Section,
    edit: impl FnOnce(&mut Value, &mut BTreeMap<String, Array>),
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
    let mut cfg = json!({"arm": "F1", "d": d, "dq": m.address.q1 - 1, "top": 4, "bands": [1, 3, 7], "soft": 4, "use_att": true, "use_ffn": false});
    let mut list = Vec::new();
    for (i, r) in m.roles.iter().enumerate() {
        let (pfx, entry) = match section {
            Section::Legacy => {
                assert_eq!(m.roles.len(), 1, "the legacy section holds one block");
                cfg["role"] = json!({"kind": r.kind.name(), "dim": r.dim, "states": r.states()});
                ("role".to_string(), None)
            }
            Section::List => {
                let p = prefix(i);
                let e = json!({"kind": r.kind.name(), "dim": r.dim, "states": r.states(), "prefix": p, "source": "test"});
                (p, Some(e))
            }
        };
        list.extend(entry);
        let mut put = |name: &str, a: Array| {
            ar.insert(format!("{pfx}_{name}"), a);
        };
        if let Some(h) = &r.hmm {
            if matches!(section, Section::Legacy) || r.kind == RoleKind::Occurrence {
                put("pi", Array::new(vec![h.k], h.pi.clone()));
                put("a", Array::new(vec![h.k, h.k], h.a.clone()));
                put("e", Array::new(vec![h.k, h.v1], h.e.clone()));
            }
        }
        put("p", Array::new(vec![r.states(), r.dim], r.p.clone()));
        put("mu", Array::new(vec![r.dim], r.mu.clone()));
        put("scl", Array::new(vec![1], vec![r.scl]));
        if let Some(t) = &r.table {
            put("table", Array::new(vec![m.v + 2, r.states()], t.clone()));
        }
    }
    if matches!(section, Section::List) && !list.is_empty() {
        cfg["roles"] = Value::Array(list);
    }
    edit(&mut cfg, &mut ar);
    let vocab: Vec<String> = (0..m.v).map(|i| format!("w{i}")).collect();
    let out = dir.join(format!("ck-{}", N.fetch_add(1, Ordering::SeqCst)));
    write(&out, &ar, &vocab, cfg, json!({}), json!({}), "test").unwrap();
    out
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("qlm-role-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn load(p: std::path::PathBuf) -> qlm_format::Result<Model> {
    Model::from_checkpoint(&Checkpoint::open(p).unwrap())
}

#[test]
fn the_role_section_round_trips_and_is_validated() {
    let dir = tmp("legacy");
    let seq = bench_data::sentence(15, bench_data::Sizes::SMALL.v, 1);
    for kind in [RoleKind::Occurrence, RoleKind::Static] {
        let m = with_role(false, kind, 21);
        let got = load(checkpoint(&dir, &m, Section::Legacy, |_, _| {})).unwrap();
        assert_eq!(got.roles.len(), 1);
        assert_eq!(got.roles[0].kind, kind);
        assert!(got.roles[0].hmm.is_some());
        assert_eq!(
            got.run(&seq, &Policy::Threshold).logp,
            m.run(&seq, &Policy::Threshold).logp
        );
    }
    // no section: no role, the base width, unchanged results
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let got = load(checkpoint(&dir, &base, Section::Legacy, |_, _| {})).unwrap();
    assert!(got.roles.is_empty());
    assert_eq!(got.width(), 2 * base.d());
    assert_eq!(
        got.run(&seq, &Policy::Threshold).logp,
        base.run(&seq, &Policy::Threshold).logp
    );
    let m = with_role(false, RoleKind::Static, 21);
    let err = |edit: &dyn Fn(&mut Value, &mut BTreeMap<String, Array>)| {
        load(checkpoint(&dir, &m, Section::Legacy, |c, a| edit(c, a)))
            .unwrap_err()
            .to_string()
    };
    assert!(err(&|_, a| {
        a.remove("role_table");
    })
    .contains("role_table"));
    assert!(err(&|c, _| {
        c.as_object_mut().unwrap().remove("role");
    })
    .contains("role arrays without config.role"));
    assert!(err(&|c, _| c["role"]["kind"] = json!("dynamic")).contains("occurrence or static"));
    // the attended kind is only declared in the list
    assert!(err(&|c, _| c["role"]["kind"] = json!("attended")).contains("config.roles"));
    assert!(err(&|c, _| c["role"]["dim"] = json!(0)).contains("at least 1"));
    // a word no state emits would make the filter's posterior 0/0 when read: refused at load
    let v1 = m.v + 1;
    assert!(err(&|_, a| {
        let e = a.get_mut("role_e").unwrap();
        for s in 0..K {
            e.data[s * v1 + 3] = 0.0;
        }
    })
    .contains("role_e: word 3 is emitted by no state"));
    assert!(err(&|_, a| a.get_mut("role_a").unwrap().data[0] = -0.1)
        .contains("role_a has a negative probability"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_roles_list_round_trips() {
    let dir = tmp("list");
    let seq = bench_data::sentence(17, bench_data::Sizes::SMALL.v, 4);
    for kinds in [
        &[RoleKind::Occurrence, RoleKind::Attended][..],
        &[RoleKind::Attended][..],
        &[RoleKind::Static, RoleKind::Attended, RoleKind::Occurrence][..],
    ] {
        let mut m = with_roles(false, kinds, 41);
        // the list format stores no HMM for a static block
        for r in &mut m.roles {
            if r.kind == RoleKind::Static {
                r.hmm = None;
            }
        }
        let got = load(checkpoint(&dir, &m, Section::List, |_, _| {})).unwrap();
        assert_eq!(
            got.roles.iter().map(|r| r.kind).collect::<Vec<_>>(),
            kinds.to_vec()
        );
        assert_eq!(got.width(), m.width());
        let (a, b) = (
            got.run(&seq, &Policy::Threshold),
            m.run(&seq, &Policy::Threshold),
        );
        assert_eq!(a.logp, b.logp, "{kinds:?}");
        assert_eq!(a.x, b.x, "{kinds:?}");
    }
    // a single occurrence block in the list loads the same model as the legacy section
    let m = with_role(false, RoleKind::Occurrence, 42);
    let a = load(checkpoint(&dir, &m, Section::List, |_, _| {})).unwrap();
    let b = load(checkpoint(&dir, &m, Section::Legacy, |_, _| {})).unwrap();
    assert_eq!(
        a.run(&seq, &Policy::Threshold).logp,
        b.run(&seq, &Policy::Threshold).logp
    );
    // the prefix "role" is a valid list prefix (its arrays are claimed by the block)
    let got = load(checkpoint(&dir, &m, Section::List, |c, a| {
        c["roles"][0]["prefix"] = json!("role");
        for n in ["pi", "a", "e", "p", "mu", "scl"] {
            let x = a.remove(&format!("g0_{n}")).unwrap();
            a.insert(format!("role_{n}"), x);
        }
    }))
    .unwrap();
    assert_eq!(got.roles[0].kind, RoleKind::Occurrence);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_roles_list_is_validated() {
    let dir = tmp("refuse");
    let m = with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 51);
    let err = |edit: &dyn Fn(&mut Value, &mut BTreeMap<String, Array>)| {
        load(checkpoint(&dir, &m, Section::List, |c, a| edit(c, a)))
            .unwrap_err()
            .to_string()
    };
    let cases: Vec<(&str, Box<dyn Fn(&mut Value, &mut BTreeMap<String, Array>)>)> = vec![
        (
            "both present",
            Box::new(|c, _| c["role"] = json!({"kind": "occurrence", "dim": DIM, "states": K})),
        ),
        ("non-empty list", Box::new(|c, _| c["roles"] = json!([]))),
        (
            "non-empty list",
            Box::new(|c, _| c["roles"] = json!({"kind": "attended"})),
        ),
        (
            "must be an object",
            Box::new(|c, _| c["roles"][1] = json!("attended")),
        ),
        (
            "occurrence, static or attended",
            Box::new(|c, _| c["roles"][1]["kind"] = json!("routed")),
        ),
        (
            "config.roles[1] lacks kind",
            Box::new(|c, _| {
                c["roles"][1].as_object_mut().unwrap().remove("kind");
            }),
        ),
        (
            "config.roles[1] lacks dim",
            Box::new(|c, _| {
                c["roles"][1].as_object_mut().unwrap().remove("dim");
            }),
        ),
        (
            "config.roles[0].states must be at least 1",
            Box::new(|c, _| c["roles"][0]["states"] = json!(0)),
        ),
        (
            "prefix",
            Box::new(|c, _| {
                c["roles"][1].as_object_mut().unwrap().remove("prefix");
            }),
        ),
        (
            "prefix",
            Box::new(|c, _| c["roles"][1]["prefix"] = json!("k-4")),
        ),
        (
            "repeats or nests",
            Box::new(|c, _| c["roles"][1]["prefix"] = json!("g0")),
        ),
        (
            "repeats or nests",
            Box::new(|c, _| c["roles"][1]["prefix"] = json!("g0_k")),
        ),
        (
            "g1_table",
            Box::new(|_, a| {
                a.remove("g1_table");
            }),
        ),
        (
            "g0_e",
            Box::new(|_, a| {
                a.remove("g0_e");
            }),
        ),
        (
            "g1_p is [",
            Box::new(|_, a| {
                a.insert(
                    "g1_p".into(),
                    Array::new(vec![K + 1, DIM], vec![0.0; (K + 1) * DIM]),
                );
            }),
        ),
        (
            "g1_mu is not finite",
            Box::new(|_, a| {
                a.insert("g1_mu".into(), Array::new(vec![DIM], vec![f64::NAN; DIM]));
            }),
        ),
        // an attended block has no HMM, and an occurrence block no table
        (
            "array g1_pi is under config.roles[1]'s prefix, but the attended kind",
            Box::new(|_, a| {
                a.insert("g1_pi".into(), Array::new(vec![K], vec![0.2; K]));
            }),
        ),
        (
            "array g0_table is under config.roles[0]'s prefix, but the occurrence kind",
            Box::new(|_, a| {
                a.insert("g0_table".into(), Array::new(vec![1], vec![0.0]));
            }),
        ),
        (
            "role arrays without config.role",
            Box::new(|_, a| {
                a.insert("role_mu".into(), Array::new(vec![DIM], vec![0.0; DIM]));
            }),
        ),
        (
            "START row",
            Box::new(|_, a| {
                let t = a.get_mut("g1_table").unwrap();
                let n = t.data.len();
                t.data[n - 1] = 0.25;
            }),
        ),
        (
            "no route to read through",
            Box::new(|c, _| {
                c["use_att"] = json!(false);
                c["arm"] = json!("F0");
            }),
        ),
    ];
    for (want, edit) in &cases {
        let e = err(edit.as_ref());
        assert!(e.contains(want), "expected {want:?} in: {e}");
    }
    // a block dropped from the list leaves its arrays unclaimed under no prefix: the readout
    // width is then wrong, and the engine refuses rather than guess
    let e = err(&|c, _| {
        c["roles"].as_array_mut().unwrap().pop();
    });
    assert!(e.contains("readout is"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_memory_flag_and_required_features_are_validated() {
    let dir = tmp("flags");
    let seq = bench_data::sentence(15, bench_data::Sizes::SMALL.v, 1);
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let want = base.run(&seq, &Policy::Threshold).logp;
    let with =
        |edit: &dyn Fn(&mut Value)| load(checkpoint(&dir, &base, Section::Legacy, |c, _| edit(c)));
    // the current name, alone or with an agreeing legacy name, loads the same model
    for edit in [
        &(|c: &mut Value| {
            c.as_object_mut().unwrap().remove("use_ffn");
            c["use_memory"] = json!(false);
        }) as &dyn Fn(&mut Value),
        &|c: &mut Value| c["use_memory"] = json!(false),
    ] {
        assert_eq!(with(edit).unwrap().run(&seq, &Policy::Threshold).logp, want);
    }
    let err = |edit: &dyn Fn(&mut Value)| with(edit).unwrap_err().to_string();
    assert!(err(&|c| c["use_memory"] = json!(true)).contains("disagree"));
    assert!(err(&|c| c["use_memory"] = json!("no")).contains("must be a boolean"));
    assert!(err(&|c| {
        c.as_object_mut().unwrap().remove("use_ffn");
    })
    .contains("lacks use_memory"));
    // a feature this engine does not implement is refused, not ignored
    let e = err(&|c| c["requires"] = json!(["future/9"]));
    assert!(
        e.contains("future/9") && e.contains("does not implement"),
        "{e}"
    );
    assert!(err(&|c| c["requires"] = json!("story/1")).contains("list of strings"));
    // the story feature is implemented, and needs its section
    assert!(err(&|c| c["requires"] = json!(["story/1"])).contains("no config.story"));
    assert_eq!(
        with(&|c| c["requires"] = json!([]))
            .unwrap()
            .run(&seq, &Policy::Threshold)
            .logp,
        want
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn role_inputs_are_what_the_features_project() {
    let seq = bench_data::sentence(15, bench_data::Sizes::SMALL.v, 3);
    let kinds = [RoleKind::Occurrence, RoleKind::Attended, RoleKind::Static];
    let m = with_roles(false, &kinds, 31);
    let n = seq.len();
    for policy in [Policy::Threshold, Policy::Matched(m.relevance.clone())] {
        let u = m.role_inputs(&seq, n, &policy);
        let g = m.role_features(&seq, n, &policy);
        for t in 0..n {
            let mut at = 0;
            for (b, r) in m.roles.iter().enumerate() {
                assert_eq!(u[t][b].len(), r.states());
                assert_eq!(r.project(&u[t][b]), g[t][at..at + r.dim], "t {t} block {b}");
                at += r.dim;
            }
        }
        // the occurrence input is the posterior after seq[..t]
        let r = &m.roles[0];
        assert!(u[0][0].iter().all(|&x| x == 0.0));
        for t in 1..n {
            assert_eq!(u[t][0], posterior(r, &seq[..t]), "t {t}");
        }
    }
}

#[test]
fn a_session_owning_its_model_matches_a_borrowing_one() {
    let seq = bench_data::sentence(12, bench_data::Sizes::SMALL.v, 5);
    let m = with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 41);
    let shared = std::sync::Arc::new(m.clone());
    let mut a = Session::new(&m, Policy::Threshold, seq.len()).unwrap();
    let mut b = Session::new(shared.clone(), Policy::Threshold, seq.len()).unwrap();
    let u = m.role_inputs(&seq, seq.len(), &Policy::Threshold);
    for (t, &tok) in seq.iter().enumerate() {
        assert_eq!(
            b.role_state()[0],
            u[t][0],
            "occurrence state before position {t}"
        );
        assert!(
            b.role_state()[1].is_empty(),
            "attended blocks keep no filter"
        );
        assert_eq!(a.next_logits(), b.next_logits());
        assert_eq!(a.push(tok), b.push(tok));
    }
    assert_eq!(a.total_logp(), b.total_logp());
    assert!(std::ptr::eq(b.model(), &*shared));
}

#[test]
fn the_value_objective_refuses_a_model_with_role_blocks() {
    // it would take the role columns' weights for the bias
    let m = with_role(false, RoleKind::Static, 3);
    let seqs = vec![bench_data::sentence(6, m.v, 1)];
    let e = ReadGraph::build(&m, &seqs, &Policy::Threshold).err();
    assert!(e.unwrap().contains("role blocks"));
}

/// Found by COMPRESSION-001's precision analysis (15 Dec): B2Y's role emissions rounded to f16 leave 1,229 words
/// with zero emission in every state. Reading such a word made the filter's posterior 0/0: NaN logits on the
/// array path, and a panic on the graph path when the token graph refused the non-finite weight. It is now refused
/// before anything changes, on both paths.
#[test]
fn a_word_no_predicted_role_state_emits_is_refused_and_nothing_changes() {
    let mut m = with_role(false, RoleKind::Occurrence, 11);
    let (v1, w) = (m.v + 1, 3usize);
    let hmm = m.roles[0].hmm.as_mut().unwrap();
    for k in 0..K {
        hmm.e[k * v1 + w] = 0.0;
    }
    for path in [ReadPath::Array, ReadPath::Graph { max_tokens: 64 }] {
        let mut s = Session::on_path(&m, Policy::Threshold, path).unwrap();
        s.try_push(1).unwrap();
        let before = s.next_logits().0;
        assert_eq!(
            s.try_push(w),
            Err(qlm_wgraph::StateError::Weight),
            "{path:?}"
        );
        assert_eq!(
            s.try_push_unscored(w),
            Err(qlm_wgraph::StateError::Weight),
            "{path:?}"
        );
        // nothing changed: the same prefix, the same finite prediction, and the session goes on
        assert_eq!(s.tokens(), vec![1], "{path:?}");
        assert_eq!(s.next_logits().0, before, "{path:?}");
        assert!(before.iter().all(|x| x.is_finite()), "{path:?}");
        assert!(s.try_push(2).unwrap().is_finite(), "{path:?}");
    }
}
