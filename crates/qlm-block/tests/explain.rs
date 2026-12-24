//! Contracts of `Model::explain`: every stage agrees with the engine's own execution.

use qlm_block::attention::{AttentionConfig, Candidates, Selection, Weighting};
use qlm_block::{bench_data, Embeddings, Model, Policy, Session, Slot};

/// A synthetic F1 with query-dependent band offsets, under the fitted (damped) rule or dense
/// softmax over every earlier word (the learned BC checkpoint's configuration).
fn model(softmax: bool, seed: u64) -> Model {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, false, seed);
    let q1 = m.address.q1;
    let mut s = seed ^ 0x5eed;
    m.relevance.qb = Some((0..4 * q1).map(|_| bench_data::lcg(&mut s)).collect());
    if softmax {
        m.attention = AttentionConfig {
            candidates: Candidates::default(),
            selection: Selection::All,
            weighting: Weighting::Softmax { temp: 1.0 },
        };
    }
    m
}

fn session_logp(m: &Model, prefix: &[usize]) -> Vec<f64> {
    let mut s = Session::new(m, Policy::Threshold, prefix.len()).unwrap();
    prefix.iter().for_each(|&t| s.push_unscored(t));
    s.next_log_probs()
}

#[test]
fn explanation_matches_the_engine() {
    for softmax in [false, true] {
        for seed in [3u64, 11, 29] {
            let m = model(softmax, seed);
            let seq = bench_data::sentence(14, m.v, seed + 1);
            for t in 0..seq.len() {
                let prefix = &seq[..t];
                let e = m.explain(prefix).unwrap();
                assert_eq!(e.t, t);
                // the distribution is the engine's, exactly
                let lp = session_logp(&m, prefix);
                let p = e.probs().unwrap();
                for (a, b) in lp.iter().zip(&p) {
                    assert!(
                        (a.exp() - b).abs() < 1e-14,
                        "softmax {softmax} seed {seed} t {t}"
                    );
                }
                // scores: the terms add up, and equal the engine's scores
                let det = m.attention_at(prefix, t);
                assert_eq!(e.candidates.len(), det.candidates.len());
                let engine = m.scores(prefix, t, &m.relevance);
                for c in &e.candidates {
                    assert_eq!(c.score, engine[c.node]);
                    assert_eq!(c.dist, t - 1 - c.node);
                    assert!((c.content + c.distance + c.by_query - c.score).abs() < 1e-12);
                }
                // weights are the routed weights
                let total: f64 = e.candidates.iter().map(|c| c.weight).sum();
                let routed: f64 = det.route.iter().map(|s| s.weight).sum();
                assert!((total - routed).abs() < 1e-12);
                if softmax && t >= 2 {
                    assert!((total - 1.0).abs() < 1e-12, "softmax weights sum to one");
                    assert!(e.candidates.iter().all(|c| c.weight > 0.0));
                }
                if t < 2 {
                    assert!(e.candidates.is_empty());
                    assert!(e.read.iter().all(|&x| x == 0.0));
                }
                // the logit contributions add up to the logits
                for cls in 0..m.v1() {
                    let [a, b, c] = e.contributions(&m, cls);
                    assert!((a + b + c - e.logits[cls]).abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn removing_the_read_is_an_intervention() {
    // Independent path: the same model with an all-zero value table reads exactly zero.
    for softmax in [false, true] {
        let m = model(softmax, 7);
        let zero = Embeddings::dense(m.d(), vec![0.0; m.value_table().rows() * m.d()]);
        let ablated = m.clone().with_values(zero);
        let seq = bench_data::sentence(12, m.v, 5);
        for t in 0..seq.len() {
            let e = m.explain(&seq[..t]).unwrap();
            let lp = session_logp(&ablated, &seq[..t]);
            for (a, b) in lp.iter().zip(e.probs_without_read().unwrap()) {
                assert!((a.exp() - b).abs() < 1e-14, "softmax {softmax} t {t}");
            }
            // and the difference is exactly the read's contribution
            for cls in 0..m.v1() {
                let [_, r, _] = e.contributions(&m, cls);
                assert!((e.logits[cls] - e.logits_without_read[cls] - r).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn distance_holds_the_band_constant() {
    // A qb on eq1's constant component only is a band bias: it must land in `distance`,
    // with nothing query-dependent left over.
    let mut m = bench_data::model(bench_data::Sizes::SMALL, false, 13);
    let q1 = m.address.q1;
    let shift = [0.3, -0.2, 0.5, -0.7];
    let mut qb = vec![0.0; 4 * q1];
    for b in 0..4 {
        qb[b * q1 + q1 - 1] = shift[b];
    }
    m.relevance.qb = Some(qb);
    let seq = bench_data::sentence(15, m.v, 2);
    let e = m.explain(&seq[..14]).unwrap();
    assert!(!e.candidates.is_empty());
    for c in &e.candidates {
        assert!((c.distance - (m.relevance.bb[c.band] + shift[c.band])).abs() < 1e-12);
        assert!(c.by_query.abs() < 1e-12);
    }
}

#[test]
fn memory_models_are_refused() {
    let m = bench_data::model(bench_data::Sizes::SMALL, true, 1);
    assert!(m.explain(&[1, 2, 3]).is_err());
}

#[test]
fn nearest_to_read_is_ranked_cosine() {
    let m = model(true, 17);
    let seq = bench_data::sentence(10, m.v, 9);
    let e = m.explain(&seq[..9]).unwrap();
    let near = e.nearest_to_read(&m, 5);
    assert_eq!(near.len(), 5);
    assert!(near.windows(2).all(|w| w[0].1 >= w[1].1));
    assert!(near.iter().all(|&(w, c)| w < m.v && c <= 1.0 + 1e-12));
}

mod common;

#[test]
fn explanation_with_role_blocks_matches_the_engine() {
    use common::roles::with_roles;
    use qlm_block::RoleKind::{Attended, Occurrence, Static};
    // FR's layout (occurrence then attended), and one of every kind; dense softmax as FR routes
    for kinds in [
        vec![Occurrence, Attended],
        vec![Static, Occurrence, Attended],
    ] {
        for seed in [5u64, 17] {
            let mut m = with_roles(false, &kinds, seed);
            m.attention = model(true, seed).attention;
            let seq = bench_data::sentence(12, m.v, seed + 3);
            for t in 0..seq.len() {
                let prefix = &seq[..t];
                let e = m.explain(prefix).unwrap();
                // the distribution is the session's, exactly
                let lp = session_logp(&m, prefix);
                for (a, b) in lp.iter().zip(e.probs().unwrap()) {
                    assert!((a.exp() - b).abs() < 1e-14, "{kinds:?} seed {seed} t {t}");
                }
                // the role columns are the engine's
                let g = &m.role_features(&seq, t + 1, &Policy::Threshold)[t];
                assert_eq!(&e.roles, g);
                // every part of a logit adds up
                for cls in 0..m.v1() {
                    let [a, b, c] = e.contributions(&m, cls);
                    let r: f64 = e.role_contributions(&m, cls).iter().sum();
                    assert!((a + b + r + c - e.logits[cls]).abs() < 1e-10);
                }
                // without the read: an empty route, so r = 0 and the attended block reads
                // nothing (u = 0); the other blocks are unchanged
                let mut at = 0;
                for (r, kind) in m.roles.iter().zip(&kinds) {
                    let (with, without) = (
                        &e.roles[at..at + r.dim],
                        &e.roles_without_read[at..at + r.dim],
                    );
                    if *kind == Attended {
                        assert_eq!(without, r.project(&vec![0.0; r.states()]));
                    } else {
                        assert_eq!(with, without);
                    }
                    at += r.dim;
                }
                let mut x = e.current.clone();
                x.extend(vec![0.0; m.d()]);
                x.extend_from_slice(&e.roles_without_read);
                assert_eq!(m.readout.logits(&x, 1), e.logits_without_read);
            }
        }
    }
}

#[test]
fn an_intervened_route_is_decoded_as_the_engine_decodes() {
    use common::roles::with_roles;
    use qlm_block::RoleKind::{Attended, Occurrence};
    let mut m = with_roles(false, &[Occurrence, Attended], 9);
    m.attention = model(true, 9).attention;
    let seq = bench_data::sentence(12, m.v, 4);
    for t in 2..seq.len() {
        let prefix = &seq[..t];
        // the engine's own route reproduces the plain explanation exactly
        let own = m.attention_route(prefix, t);
        let a = m.explain(prefix).unwrap();
        let b = m.explain_with_route(prefix, &own).unwrap();
        assert_eq!(a.logits, b.logits);
        assert_eq!(a.roles, b.roles);
        // weight 1 on one earlier word: the read is that word's value row, the attended block
        // reads its table row, and the logits are the readout of that state
        for j in 0..t - 1 {
            let route = vec![Slot {
                node: j,
                weight: 1.0,
            }];
            let e = m.explain_with_route(prefix, &route).unwrap();
            assert_eq!(e.read, m.value_table().row(prefix[j]));
            let w: Vec<f64> = e.candidates.iter().map(|c| c.weight).collect();
            assert_eq!(w.iter().sum::<f64>(), 1.0);
            assert_eq!(
                e.candidates.iter().find(|c| c.node == j).unwrap().weight,
                1.0
            );
            // Apply the intervention only at t. Earlier prefixes cannot read its occupant.
            let mut routes = m.routes(&seq[..=t], &Policy::Threshold);
            routes[t] = route.clone();
            let g = &m.role_features(&seq, t + 1, &Policy::Explicit(routes))[t];
            assert_eq!(&e.roles, g);
            let mut x = e.current.clone();
            x.extend_from_slice(&e.read);
            x.extend_from_slice(&e.roles);
            assert_eq!(m.readout.logits(&x, 1), e.logits);
            // the ablation does not depend on the route
            assert_eq!(e.logits_without_read, a.logits_without_read);
        }
    }
}

#[test]
fn an_intervened_route_is_validated() {
    let m = model(true, 2);
    let seq = bench_data::sentence(8, m.v, 1);
    let p = &seq[..6];
    let one = |node, weight| vec![Slot { node, weight }];
    assert!(m.explain_with_route(p, &one(4, 1.0)).is_ok());
    assert!(
        m.explain_with_route(p, &one(5, 1.0)).is_err(),
        "the current word"
    );
    assert!(
        m.explain_with_route(p, &one(9, 1.0)).is_err(),
        "beyond the prefix"
    );
    assert!(m.explain_with_route(p, &one(1, -0.5)).is_err());
    assert!(m.explain_with_route(p, &one(1, f64::NAN)).is_err());
    let mut none = bench_data::model(bench_data::Sizes::SMALL, false, 2);
    none.arm.attention = false;
    assert!(none.explain_with_route(p, &one(1, 1.0)).is_err());
}
