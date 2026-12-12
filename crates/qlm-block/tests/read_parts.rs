//! Per-read introspection ([`qlm_block::read_parts`], engine requirement 16):
//! - every read's contribution equals what ablating it through a session takes away, the method
//!   it replaces, on legacy, second-pass, further-head and distance-aware story-read models;
//! - base + contributions is the state before the interaction block;
//! - the one-pass story features and a session's inspection give the session's own readout
//!   inputs bit for bit, on both read paths, and the same reads as each other;
//! - inspecting changes nothing a session computes; candidates, scores and nodes are the
//!   addressing's own;
//! - refusals happen before any row.

mod common;

use common::roles::with_roles;
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::story::StoryError;
use qlm_block::*;

const LIMITS: StoryLimits = StoryLimits { max_tokens: 400 };

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

fn embeddings(m: &Model, seed: u64) -> Embeddings {
    Embeddings::dense(m.d(), rand(m.embed.rows() * m.d(), 0.7, seed))
}

fn with_reads(mut m: Model, context: bool, heads: usize, window: usize) -> Model {
    let (din, d) = (m.first_pass_width(), m.d());
    let u = |seed| Some(ContextValue::new(din, d, rand(din * d, 0.2, seed)).unwrap());
    if context {
        m.context = u(5);
    }
    for i in 0..heads {
        let mut h = Head {
            relevance: m.relevance.clone(),
            attention: m.attention,
            values: embeddings(&m, 40 + i as u64),
            // one head with a context map, one without
            context: u(50).filter(|_| i == 0),
        };
        h.relevance.m = rand(h.relevance.m.len(), 0.8, 60 + i as u64);
        m.heads.push(h);
    }
    if window > 0 {
        let (rows, rank) = (m.embed.rows(), 2);
        let read = StoryRead::new(StoryReadParts {
            window,
            d,
            din,
            rank,
            values: rand(rows * d, 0.5, 3),
            q: rand(din * rank, 0.6, 4),
            k: rand(d * rank, 0.6, 5),
            distance: Some(DistanceParts {
                value_maps: rand(window * d * d, 0.4, 6),
                query_bias: rand(din * window, 0.5, 7),
                bias: rand(window, 0.8, 8),
            }),
        });
        m = m.with_story_read(Some(read.unwrap())).unwrap();
    }
    m
}

fn block(m: &Model) -> Interaction {
    let (din, rank, dout) = (m.width(), 3, 2 * m.d());
    Interaction::new(InteractionParts {
        din,
        rank,
        dout,
        at: 0,
        mu: rand(din, 0.3, 9),
        sd: vec![0.8; din],
        p: rand(din * rank, 0.4, 11),
        r: rand(din * rank, 0.4, 12),
        o: rand(rank * dout, 0.4, 13),
    })
    .unwrap()
}

/// Models making one read, every kind of read, and a story read on a single-read model.
fn models() -> Vec<Model> {
    let small = || bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let roles = || with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4);
    vec![
        small(),
        with_reads(roles(), true, 2, 2),
        with_reads(small(), false, 0, 1),
        with_reads(roles(), false, 1, 3),
    ]
}

/// A story with an END-only sentence and an unfinished last sentence.
fn story(m: &Model) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, n) in [4, 6, 1, 3, 5].into_iter().enumerate() {
        let mut s = bench_data::sentence(n, m.v, 30 + i as u64);
        *s.last_mut().unwrap() = m.end();
        out.extend(s);
    }
    out.extend(bench_data::sentence(4, m.v, 90).iter().map(|&t| t % m.v));
    out
}

fn states(m: &Model, toks: &[usize], path: ReadPath) -> Vec<Vec<f64>> {
    let mut s = StorySession::on_path(m, Policy::Threshold, LIMITS, path).unwrap();
    toks.iter()
        .map(|&t| {
            let x = s.readout_input();
            s.push_unscored(t).unwrap();
            x
        })
        .collect()
}

fn features(m: &Model, toks: &[usize]) -> Vec<(Vec<f64>, ReadParts)> {
    let mut out = Vec::new();
    story_features(m, toks, &Policy::Threshold, LIMITS, |r| {
        assert_eq!(r.index, out.len());
        out.push((r.x.to_vec(), r.reads.clone()))
    })
    .unwrap();
    assert_eq!(out.len(), toks.len());
    out
}

/// The model with one read removed, the research layer's ablation.
fn without(m: &Model, s: ReadSource) -> Model {
    let mut m = m.clone();
    let zero = Embeddings::dense(m.d(), vec![0.0; m.embed.rows() * m.d()]);
    match s {
        ReadSource::Primary => m = m.with_values(zero),
        ReadSource::PrimaryContext => m.context = None,
        ReadSource::Head(i) => m.heads[i].values = zero,
        ReadSource::HeadContext(i) => m.heads[i].context = None,
        ReadSource::Story => m = m.with_story_read(None).unwrap(),
    }
    m
}

fn close(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-12, "{what}, column {i}: {x} against {y}");
    }
}

#[test]
fn contributions_equal_session_ablations() {
    for (k, m) in models().into_iter().enumerate() {
        let (toks, d) = (story(&m), m.d());
        let rows = features(&m, &toks);
        let full = states(&m, &toks, ReadPath::Array);
        for (p, &source) in m.read_sources().iter().enumerate() {
            let ablated = states(&without(&m, source), &toks, ReadPath::Array);
            let mut acted = false;
            for (t, (_, r)) in rows.iter().enumerate() {
                assert_eq!(r.parts[p].source, source);
                let diff: Vec<f64> = full[t]
                    .iter()
                    .zip(&ablated[t])
                    .map(|(a, b)| a - b)
                    .collect();
                let mut want = vec![0.0; m.width()];
                want[d..2 * d].copy_from_slice(&r.parts[p].contribution);
                close(&diff, &want, &format!("model {k}, {source}, row {t}"));
                acted |= want.iter().any(|x| x.abs() > 1e-6);
            }
            assert!(acted, "model {k}: {source} reads nothing (a vacuous test)");
        }
    }
}

#[test]
fn features_and_inspection_equal_the_sessions_states() {
    for m in models() {
        let mut m = m.clone().with_interaction(Some(block(&m))).unwrap();
        m.story = Some(memory(m.v1(), PARAMS, 7));
        let (toks, d) = (story(&m), m.d());
        let rows = features(&m, &toks);
        for path in [ReadPath::Array, ReadPath::Graph { max_tokens: 400 }] {
            let plain = states(&m, &toks, path);
            let mut s = StorySession::on_path(&m, Policy::Threshold, LIMITS, path).unwrap();
            for (t, &tok) in toks.iter().enumerate() {
                let i = s.inspect();
                assert_eq!(i.x, plain[t]);
                assert_eq!(i.x, rows[t].0, "row {t}");
                assert_eq!(i.reads, rows[t].1, "row {t}");
                assert_eq!(
                    s.readout_input(),
                    plain[t],
                    "inspection changed the session"
                );
                let mut sum = i.reads.base.clone();
                assert!(sum[d..2 * d].iter().all(|&x| x == 0.0));
                for p in &i.reads.parts {
                    (sum[d..2 * d].iter_mut().zip(&p.contribution)).for_each(|(a, b)| *a += b);
                }
                close(&sum, &i.reads.combined, "base + contributions");
                let mut x = i.reads.combined.clone();
                m.interaction.as_ref().unwrap().apply(&mut x);
                assert_eq!(x, i.x);
                s.push_unscored(tok).unwrap();
            }
        }
    }
}

#[test]
fn candidates_name_their_tokens_and_nodes_and_explain_the_weights() {
    let m = models().remove(1);
    let toks = story(&m);
    let mut s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let mut seen = 0;
    for &tok in &toks {
        let i = s.inspect();
        let tg = s.token_graph_ref().unwrap();
        let g = tg.graph();
        let g = g.borrow();
        for a in &i.addressed {
            let part = (i.reads.parts.iter()).find(|p| p.source == a.source);
            let route = &part.unwrap().route;
            for slot in route {
                assert!(a.candidates.iter().any(|c| c.index == slot.node));
            }
            for c in a.candidates.iter().filter(|c| !c.is_start()) {
                // the node's value row is the row of the token the candidate names
                let row = g.dense(c.node.unwrap(), tg.value()).unwrap();
                assert_eq!(row.to_vec(), m.value_table().row(c.token).to_vec());
            }
            if a.source == ReadSource::Story {
                assert_eq!(route.len(), a.candidates.len());
                let z: f64 = a.candidates.iter().map(|c| c.score.exp()).sum();
                for (c, slot) in a.candidates.iter().zip(route) {
                    assert!((c.score.exp() / z - slot.weight).abs() < 1e-12);
                    seen += 1;
                }
                // distinct occurrences, in story order, before the current sentence
                let n: Vec<_> = a.candidates.iter().map(|c| c.node.unwrap()).collect();
                assert!(n.windows(2).all(|w| w[0] < w[1]));
                assert!(n.iter().all(|&x| x < tg.sentence()));
            }
        }
        drop(g);
        s.push_unscored(tok).unwrap();
    }
    assert!(seen > 0);
}

#[test]
fn refusals_come_before_any_row() {
    let m = models().remove(2);
    let run = |m: &Model, toks: &[usize], p: &Policy, max_tokens| {
        let r = story_features(m, toks, p, StoryLimits { max_tokens }, |_| panic!("a row"));
        r.unwrap_err()
    };
    let end = m.end();
    let t = Policy::Threshold;
    assert_eq!(
        run(&m, &[0, end + 1], &t, 9),
        StoryError::Token { tok: end + 1, end }
    );
    assert_eq!(run(&m, &[0, 1], &t, 1), StoryError::Full { max_tokens: 1 });
    let e = Policy::Explicit(vec![Vec::new()]);
    assert!(matches!(run(&m, &[0], &e, 9), StoryError::Unsupported(_)));
    let mut none = m.clone();
    none.arm.attention = false;
    assert!(matches!(
        run(&none, &[0], &t, 9),
        StoryError::Unsupported(_)
    ));
    let mut rows = 0;
    story_features(&m, &[], &t, LIMITS, |_| rows += 1).unwrap();
    assert_eq!(rows, 0);
}
