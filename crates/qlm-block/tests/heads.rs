//! Further heads and contextual values ([`qlm_block::heads`]):
//! - every execution path agrees: full runs, fast execution and incremental sessions (scored and
//!   unscored appends), bit for bit;
//! - the read equals an independent reconstruction from the base model's own provenance
//!   (first-pass states = the base model's reads and role columns) and the heads' routes;
//! - zero further values and zero context maps leave the model unchanged;
//! - checkpoints round-trip; requirements, shapes, finiteness, prefixes and unsupported models
//!   are refused; interventions and explanations refuse such models;
//! - story sessions run over them.

mod common;

use common::roles::with_roles;
use common::story_ck::{checkpoint, load, tmp};
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::*;
use qlm_format::Array;
use serde_json::json;

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

/// A further head: the primary relevance with a local band bias, its own values and context.
fn head(m: &Model, seed: u64, ctx: bool) -> Head {
    let mut relevance = m.relevance.clone();
    relevance.bb[1] += 3.0;
    let (rows, d) = (m.embed.rows(), m.d());
    Head {
        relevance,
        attention: AttentionConfig {
            candidates: Candidates::default(),
            selection: Selection::All,
            weighting: Weighting::Softmax { temp: 1.0 },
        },
        values: Embeddings::dense(d, rand(rows * d, 0.5, seed)),
        context: ctx.then(|| {
            ContextValue::new(
                m.first_pass_width(),
                d,
                rand(m.first_pass_width() * d, 0.2, seed + 1),
            )
            .unwrap()
        }),
    }
}

/// The base model with a learned primary value table, a primary context map and two heads.
fn rich(base: &Model) -> Model {
    let (rows, d) = (base.embed.rows(), base.d());
    let mut m = base
        .clone()
        .with_values(Embeddings::dense(d, rand(rows * d, 0.5, 3)));
    m.context = Some(
        ContextValue::new(
            m.first_pass_width(),
            d,
            rand(m.first_pass_width() * d, 0.2, 5),
        )
        .unwrap(),
    );
    m.heads = vec![head(&m, 7, true), head(&m, 9, false)];
    m
}

fn bases() -> Vec<Model> {
    vec![
        bench_data::model(bench_data::Sizes::SMALL, false, 21),
        with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4),
    ]
}

fn sentences(v: usize) -> Vec<Vec<usize>> {
    (0..6)
        .map(|k| {
            let mut s = bench_data::sentence(5 + 2 * k, v, 30 + k as u64);
            if s.len() > 5 {
                s[4] = s[1]; // a repeated word: identical tokens, different contexts
            }
            s
        })
        .collect()
}

#[test]
fn every_execution_path_agrees_bit_for_bit() {
    for base in bases() {
        let m = rich(&base);
        for seq in sentences(m.v) {
            let full = m.run(&seq, &Policy::Threshold);
            let fast = m.execute(&seq, &Policy::Threshold, Mode::Fast);
            assert_eq!(full.logp, fast.logp);
            let mut s = Session::new(&m, Policy::Threshold, seq.len()).unwrap();
            for (t, &y) in seq.iter().enumerate() {
                if t % 3 == 1 {
                    s.push_unscored(y);
                } else {
                    assert_eq!(s.push(y), full.logp[t], "position {t}");
                }
            }
        }
    }
}

#[test]
fn the_read_matches_an_independent_reconstruction() {
    for base in bases() {
        let m = rich(&base);
        let d = m.d();
        for seq in sentences(m.v) {
            let tr = m.run(&seq, &Policy::Threshold);
            // first-pass states from the base model (embedding values, no heads): [r | g]
            let b = base.run(&seq, &Policy::Threshold);
            let w = base.width();
            let first: Vec<Vec<f64>> = (0..seq.len())
                .map(|t| {
                    let mut s = b.r[t].clone();
                    s.extend_from_slice(&b.x[(t + 1) * w - base.role_width()..(t + 1) * w]);
                    s
                })
                .collect();
            let add_ctx = |c: &ContextValue, route: &Route, r: &mut Vec<f64>| {
                for sl in route {
                    let st = &first[sl.node + 1];
                    for (i, x) in st.iter().enumerate() {
                        for k in 0..d {
                            r[k] += sl.weight * x * c.u[i * d + k];
                        }
                    }
                }
            };
            for t in 0..seq.len() {
                assert_eq!(
                    tr.routes[t], b.routes[t],
                    "the primary route is the base model's"
                );
                let mut r = vec![0.0; d];
                for sl in &tr.routes[t] {
                    for k in 0..d {
                        r[k] += sl.weight * m.value_table().row(seq[sl.node])[k];
                    }
                }
                add_ctx(m.context.as_ref().unwrap(), &tr.routes[t], &mut r);
                for h in &m.heads {
                    let hr = m.head_route(h, &seq, t);
                    let total: f64 = hr.iter().map(|s| s.weight).sum();
                    assert!(hr.is_empty() || (total - 1.0).abs() < 1e-12);
                    for sl in &hr {
                        for k in 0..d {
                            r[k] += sl.weight * h.values.row(seq[sl.node])[k];
                        }
                    }
                    if let Some(c) = &h.context {
                        add_ctx(c, &hr, &mut r);
                    }
                }
                let diff = r
                    .iter()
                    .zip(&tr.r[t])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(diff < 1e-12, "position {t}: {diff}");
                // the rest of the state is the base model's (current embedding, role columns)
                let (x, xb) = (&tr.x[t * w..(t + 1) * w], &b.x[t * w..(t + 1) * w]);
                assert_eq!(x[..d], xb[..d]);
                assert_eq!(x[2 * d..], xb[2 * d..]);
            }
            // identical words in different contexts now read differently through the context map
        }
    }
}

#[test]
fn zero_heads_and_context_change_nothing() {
    for base in bases() {
        let (rows, d) = (base.embed.rows(), base.d());
        let vals = base
            .clone()
            .with_values(Embeddings::dense(d, rand(rows * d, 0.5, 3)));
        let mut z = vals.clone();
        z.context = Some(
            ContextValue::new(z.first_pass_width(), d, vec![0.0; z.first_pass_width() * d])
                .unwrap(),
        );
        let mut h = head(&z, 7, true);
        h.values = Embeddings::dense(d, vec![0.0; rows * d]);
        h.context = Some(
            ContextValue::new(z.first_pass_width(), d, vec![0.0; z.first_pass_width() * d])
                .unwrap(),
        );
        z.heads = vec![h];
        assert!(z.second_pass() && !vals.second_pass());
        for seq in sentences(base.v) {
            let (a, b) = (
                z.run(&seq, &Policy::Threshold),
                vals.run(&seq, &Policy::Threshold),
            );
            assert_eq!(a.x, b.x);
            assert_eq!(a.logp, b.logp);
        }
    }
}

fn write_rich(
    dir: &std::path::Path,
    m: &Model,
    edit: impl FnOnce(&mut serde_json::Value, &mut std::collections::BTreeMap<String, Array>),
) -> std::path::PathBuf {
    let mem = memory(m.v1(), PARAMS, 13);
    let (rows, d) = (m.embed.rows(), m.d());
    let q1 = m.address.q1;
    let din = m.first_pass_width();
    let dense = |e: &Embeddings| (0..rows).flat_map(|r| e.row(r)).collect::<Vec<f64>>();
    let mm = m.clone();
    checkpoint(dir, m, &mem, move |cfg, ar| {
        cfg["requires"] = json!(["story/1", "values/1", "heads/1", "context-value/1"]);
        ar.insert(
            "values".into(),
            Array::new(vec![rows, d], dense(mm.value_table())),
        );
        ar.insert(
            "context".into(),
            Array::new(vec![din, d], mm.context.as_ref().unwrap().u.clone()),
        );
        let mut list = Vec::new();
        for (i, h) in mm.heads.iter().enumerate() {
            let p = format!("head{}", i + 2);
            ar.insert(
                format!("{p}_m"),
                Array::new(vec![q1, q1], h.relevance.m.clone()),
            );
            ar.insert(
                format!("{p}_bb"),
                Array::new(vec![4], h.relevance.bb.to_vec()),
            );
            ar.insert(
                format!("{p}_values"),
                Array::new(vec![rows, d], dense(&h.values)),
            );
            if let Some(c) = &h.context {
                ar.insert(
                    format!("{p}_context"),
                    Array::new(vec![din, d], c.u.clone()),
                );
            }
            list.push(json!({"prefix": p, "attention": h.attention.to_json()}));
        }
        cfg["heads"] = json!(list);
        edit(cfg, ar);
    })
}

#[test]
fn checkpoints_round_trip_and_refuse_what_they_must() {
    let dir = tmp("heads");
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let m = rich(&base);
    let got = load(write_rich(&dir, &m, |_, _| {})).unwrap();
    assert_eq!(got.heads.len(), 2);
    for seq in sentences(m.v) {
        assert_eq!(
            got.run(&seq, &Policy::Threshold).logp,
            m.run(&seq, &Policy::Threshold).logp
        );
    }
    let refused = |what: &str,
                   e: Box<
        dyn FnOnce(&mut serde_json::Value, &mut std::collections::BTreeMap<String, Array>),
    >| {
        assert!(load(write_rich(&dir, &m, e)).is_err(), "{what} is refused");
    };
    refused(
        "heads without heads/1",
        Box::new(|c, _| c["requires"] = json!(["story/1", "values/1", "context-value/1"])),
    );
    refused(
        "context without context-value/1",
        Box::new(|c, _| c["requires"] = json!(["story/1", "values/1", "heads/1"])),
    );
    refused(
        "context-value/1 without context",
        Box::new(|_, a| {
            a.remove("context");
        }),
    );
    refused(
        "heads/1 without config.heads",
        Box::new(|c, _| {
            c.as_object_mut().unwrap().remove("heads");
        }),
    );
    refused(
        "an empty head list",
        Box::new(|c, _| c["heads"] = json!([])),
    );
    refused(
        "a missing head array",
        Box::new(|_, a| {
            a.remove("head2_values");
        }),
    );
    refused(
        "a misshapen context",
        Box::new(|_, a| {
            let x = a.get("context").unwrap().clone();
            a.insert(
                "context".into(),
                Array::new(
                    vec![x.shape[0] - 1, x.shape[1]],
                    x.data[..(x.shape[0] - 1) * x.shape[1]].to_vec(),
                ),
            );
        }),
    );
    refused(
        "a non-finite head value",
        Box::new(|_, a| {
            a.get_mut("head3_values").unwrap().data[2] = f64::NAN;
        }),
    );
    refused(
        "an unknown head array",
        Box::new(|_, a| {
            a.insert("head2_extra".into(), Array::new(vec![1], vec![0.0]));
        }),
    );
    refused(
        "a repeated prefix",
        Box::new(|c, _| c["heads"][1]["prefix"] = json!("head2")),
    );
    refused(
        "a head without attention",
        Box::new(|c, _| {
            c["heads"][0].as_object_mut().unwrap().remove("attention");
        }),
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn interventions_and_explanations_refuse_second_pass_models() {
    let m = rich(&bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let seq = &sentences(m.v)[2];
    assert!(m.explain(&seq[..5]).is_err());
    let tr = m.run(seq, &Policy::Threshold);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.intervene(&tr, &[])));
    assert!(r.is_err());
}

#[test]
fn story_sessions_run_over_heads() {
    let mut m = rich(&bench_data::model(bench_data::Sizes::SMALL, false, 21));
    m.story = Some(memory(m.v1(), PARAMS, 17));
    let story: Vec<Vec<usize>> = sentences(m.v).into_iter().take(3).collect();
    let mut s = StorySession::new(&m, Policy::Threshold, StoryLimits { max_tokens: 1000 }).unwrap();
    let mut total = 0.0;
    for sent in &story {
        for &t in sent {
            total += s.push(t).unwrap();
        }
    }
    let full = score_story(
        &m,
        &story,
        &Policy::Threshold,
        StoryLimits { max_tokens: 1000 },
    )
    .unwrap();
    let f: f64 = full.iter().sum();
    assert_eq!(total, f);
}
