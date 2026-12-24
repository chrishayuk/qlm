//! Execution modes, incremental sessions and the partial top-k selection: each must reproduce
//! the reference path exactly (bit for bit), not to a tolerance.

use qlm_block::*;

fn models() -> Vec<Model> {
    let mut out = Vec::new();
    for mem in [false, true] {
        for v2 in [false, true] {
            if v2 && !mem {
                continue;
            }
            let mut m = bench_data::model(bench_data::Sizes::SMALL, mem, 21);
            if v2 {
                m.memory = Some(m.memory.take().unwrap().v2());
            }
            // every attention configuration must keep batch, session and intervention paths identical
            for cfg in configs() {
                let mut v = m.clone();
                v.attention = cfg;
                out.push(v);
            }
        }
    }
    out
}

fn configs() -> Vec<AttentionConfig> {
    let soft = Weighting::Softmax { temp: 0.05 };
    let c = |self_node, start, window| Candidates {
        self_node,
        start,
        window,
    };
    vec![
        AttentionConfig::legacy(4),
        AttentionConfig {
            candidates: c(false, false, None),
            selection: Selection::PositiveTopK(4),
            weighting: Weighting::UnitSum,
        },
        AttentionConfig {
            candidates: c(false, false, None),
            selection: Selection::All,
            weighting: soft,
        },
        AttentionConfig {
            candidates: c(false, false, None),
            selection: Selection::All,
            weighting: Weighting::Uniform,
        },
        AttentionConfig {
            candidates: c(true, true, None),
            selection: Selection::All,
            weighting: soft,
        },
        AttentionConfig {
            candidates: c(false, false, Some(3)),
            selection: Selection::TopK(2),
            weighting: soft,
        },
    ]
}

fn policies(m: &Model) -> Vec<Policy> {
    let mut s = 5u64;
    let other = Relevance {
        m: (0..m.address.q1 * m.address.q1)
            .map(|_| bench_data::lcg(&mut s))
            .collect(),
        bb: [0.0, 0.1, -0.1, 0.2],
        qb: None,
    };
    vec![Policy::Threshold, Policy::Matched(other)]
}

#[test]
fn every_mode_predicts_identically() {
    for m in models() {
        for pol in policies(&m) {
            for k in 0..6 {
                let seq = bench_data::sentence(3 + 7 * k, m.v, 40 + k as u64);
                let full = m.run(&seq, &pol);
                let fast = m.execute(&seq, &pol, Mode::Fast);
                let insp = m.execute(&seq, &pol, Mode::Inspect);
                let repl = m.execute(&seq, &pol, Mode::Full);
                assert_eq!(fast.logp, full.logp);
                assert_eq!(insp.logp, full.logp);
                assert_eq!(repl.logp, full.logp);
                assert!(fast.provenance.is_none());
                let it = insp.provenance.unwrap();
                assert!(
                    !it.intervenable()
                        && it.routes == full.routes
                        && it.act == full.act
                        && it.x == full.x
                );
                assert!(repl.provenance.unwrap().intervenable());
            }
        }
    }
}

#[test]
fn a_session_reproduces_full_prefix_execution_bit_for_bit() {
    for m in models() {
        for pol in policies(&m) {
            for (k, n) in [5usize, 20, 60, 300].into_iter().enumerate() {
                let seq = bench_data::sentence(n, m.v, 90 + k as u64);
                let full = m.run(&seq, &pol);
                let mut sess = Session::new(&m, pol.clone(), seq.len()).unwrap();
                for (t, &tok) in seq.iter().enumerate() {
                    // the next-token distribution equals the full run's row at t
                    let lp = sess.next_log_probs();
                    let row = &full.z[t * m.v1()..(t + 1) * m.v1()];
                    for (a, z) in lp.iter().zip(row) {
                        assert_eq!(*a, z - full.lse[t]);
                    }
                    assert_eq!(sess.push(tok), full.logp[t]);
                }
                let routes: Vec<Route> = sess
                    .history()
                    .iter()
                    .map(|h| h.as_ref().unwrap().0.clone())
                    .collect();
                assert_eq!(routes, full.routes);
                assert_eq!(sess.total_logp(), Some(full.logp.iter().sum::<f64>()));
                assert_eq!(sess.unscored(), 0);
            }
        }
    }
    let m = bench_data::model(bench_data::Sizes::SMALL, true, 1);
    assert!(Session::new(&m, Policy::Explicit(vec![]), 1).is_err());
    // a partially scored session never reports a loss
    let mut s = Session::new(&m, Policy::Threshold, 3).unwrap();
    s.push(3);
    s.push_unscored(4);
    let lp = s.push(5);
    assert!(lp.is_finite());
    assert_eq!(s.total_logp(), None);
    assert_eq!(s.unscored(), 1);
    assert!(s.history().iter().flatten().all(|(_, l)| l.is_finite()));
}

#[test]
#[should_panic(expected = "Full-mode provenance")]
fn interventions_need_a_full_mode_provenance() {
    let m = bench_data::model(bench_data::Sizes::SMALL, true, 2);
    let seq = bench_data::sentence(12, m.v, 3);
    let tr = m
        .execute(&seq, &Policy::Threshold, Mode::Inspect)
        .provenance
        .unwrap();
    m.intervene(
        &tr,
        &[Intervention::DecoderColumn {
            class: 0,
            column: vec![0.0; m.width() + 1],
        }],
    );
}

#[test]
fn partial_top_k_equals_the_full_sort() {
    let mut s = 11u64;
    for n in [0usize, 1, 3, 17, 100, 1024, 5000] {
        for ties in [false, true] {
            let scores: Vec<f64> = (0..n)
                .map(|_| {
                    let x = bench_data::lcg(&mut s);
                    if ties {
                        (x * 8.0).round() / 8.0
                    } else {
                        x
                    }
                })
                .collect();
            for k in [0usize, 1, 2, 4, 7, 64, n] {
                assert_eq!(
                    top_k(&scores, k, |_, _| true),
                    address::top_k_full_sort(&scores, k, |_, _| true),
                    "n {n} k {k} ties {ties}"
                );
                assert_eq!(
                    top_k(&scores, k, |_, v| v > 0.0),
                    address::top_k_full_sort(&scores, k, |_, v| v > 0.0)
                );
                assert_eq!(
                    top_k(&scores, k, |j, _| j % 3 != 1),
                    address::top_k_full_sort(&scores, k, |j, _| j % 3 != 1)
                );
            }
        }
    }
}

#[test]
fn the_legacy_configuration_is_the_fitted_rule() {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    assert_eq!(m.attention, AttentionConfig::legacy(m.top));
    let seq = bench_data::sentence(40, m.v, 7);
    for t in 0..seq.len() {
        let s = m.scores(&seq, t, &m.relevance);
        assert_eq!(
            m.attention_route(&seq, t),
            threshold_route(&s, m.top),
            "t {t}"
        );
    }
}

#[test]
fn attention_configurations_round_trip_and_validate() {
    for cfg in configs() {
        let v = cfg.to_json();
        assert!(
            !v.to_string().contains("0.05,"),
            "floats are stored as strings: {v}"
        );
        assert_eq!(AttentionConfig::from_json(&v).unwrap(), cfg);
    }
    let bad = |s: &str| AttentionConfig::from_json(&serde_json::from_str(s).unwrap()).is_err();
    assert!(
        bad(r#"{"selection": "all", "weighting": "damped"}"#),
        "damped needs positive selection"
    );
    assert!(bad(
        r#"{"selection": "all", "weighting": "softmax", "temp": "-1"}"#
    ));
    assert!(
        bad(r#"{"selection": "all", "weighting": "softmax", "temp": 0.5}"#),
        "temp must be a string"
    );
    assert!(
        bad(r#"{"selection": "top_k", "weighting": "uniform"}"#),
        "top_k needs k"
    );
    assert!(bad(r#"{"selection": "nearest", "weighting": "uniform"}"#));
}

#[test]
fn selection_weighting_and_candidates_behave_as_specified() {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let seq = bench_data::sentence(30, m.v, 9);
    let with = |cfg: AttentionConfig| {
        let mut x = m.clone();
        x.attention = cfg;
        x
    };
    let soft = Weighting::Softmax { temp: 1.0 };
    let none = Candidates::default();
    let unit = with(AttentionConfig {
        candidates: none,
        selection: Selection::PositiveTopK(4),
        weighting: Weighting::UnitSum,
    });
    let dense = with(AttentionConfig {
        candidates: none,
        selection: Selection::All,
        weighting: soft,
    });
    let uni = with(AttentionConfig {
        candidates: none,
        selection: Selection::All,
        weighting: Weighting::Uniform,
    });
    let both = with(AttentionConfig {
        candidates: Candidates {
            self_node: true,
            start: true,
            window: None,
        },
        selection: Selection::All,
        weighting: soft,
    });
    let win = with(AttentionConfig {
        candidates: Candidates {
            window: Some(3),
            ..none
        },
        selection: Selection::All,
        weighting: soft,
    });
    for t in 0..seq.len() {
        let base = m.attention_route(&seq, t);
        let unit_mass = |r: &Route| {
            r.is_empty() || (r.iter().map(|s| s.weight).sum::<f64>() - 1.0).abs() < 1e-12
        };
        // unit-sum: the fitted nodes, unit mass
        let u = unit.attention_route(&seq, t);
        assert_eq!(
            u.iter().map(|s| s.node).collect::<Vec<_>>(),
            base.iter().map(|s| s.node).collect::<Vec<_>>()
        );
        assert!(unit_mass(&u));
        // dense softmax and uniform: every earlier word, unit mass; uniform weights equal
        let n = t.saturating_sub(1);
        let (d, un) = (dense.attention_route(&seq, t), uni.attention_route(&seq, t));
        assert_eq!((d.len(), un.len()), (n, n));
        assert!(unit_mass(&d) && unit_mass(&un));
        assert!(un.iter().all(|s| (s.weight - 1.0 / n as f64).abs() < 1e-15));
        // self and START: two more candidates from position 1
        let b = both.attention_route(&seq, t);
        assert_eq!(b.len(), if t == 0 { 0 } else { n + 2 }, "t {t}");
        if t >= 1 {
            assert!(b.iter().any(|s| s.node == t - 1) && b.iter().any(|s| s.node == START_NODE));
        }
        // a window of 3: only distances 1..=3
        assert!(win
            .attention_route(&seq, t)
            .iter()
            .all(|s| t - 1 - s.node <= 3));
        // inspection reports the same route, its mass, and an effective count within bounds
        let det = both.attention_at(&seq, t);
        assert_eq!(det.route, b);
        assert!(det.route.is_empty() || (det.mass - 1.0).abs() < 1e-12);
        assert!(det.effective_reads <= det.candidates.len() as f64 + 1e-9);
    }
    // a START read reads START's row, and the read graph's objective is the model's own loss
    let run = both.run(&seq, &Policy::Threshold);
    assert!(run.logp.iter().all(|x| x.is_finite()));
    let g = ReadGraph::build(&both, std::slice::from_ref(&seq), &Policy::Threshold).unwrap();
    let v0: Vec<f64> = (0..both.embed.rows())
        .flat_map(|k| both.embed.row(k))
        .collect();
    let f = g.objective(&v0, &v0, 0.0).0;
    let nats = -run.logp.iter().sum::<f64>();
    assert!((f - nats).abs() <= 1e-10 * nats.abs(), "{f} vs {nats}");
}

#[test]
fn query_dependent_band_offsets() {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let seq = bench_data::sentence(25, m.v, 3);
    let q1 = m.address.q1;
    let mut s = 7u64;
    let qb: Vec<f64> = (0..4 * q1).map(|_| bench_data::lcg(&mut s)).collect();
    let mut x = m.clone();
    x.relevance.qb = Some(qb.clone());
    let vec = |tok: usize| m.address.eq1[tok * q1..(tok + 1) * q1].to_vec();
    for t in 2..seq.len() {
        let base = m.scores(&seq, t, &m.relevance);
        let with = x.scores(&seq, t, &x.relevance);
        let q = vec(seq[t - 1]);
        for j in 0..t - 1 {
            let b = m.address.band(t - 1 - j);
            let off: f64 = q
                .iter()
                .zip(&qb[b * q1..(b + 1) * q1])
                .map(|(a, c)| a * c)
                .sum();
            assert!((with[j] - base[j] - off).abs() < 1e-12, "t {t} j {j}");
        }
    }
    // a qb on eq1's constant component only (its last entry is 1) is a plain band-bias shift
    let mut c = vec![0.0; 4 * q1];
    let shift = [0.3, -0.2, 0.5, -0.7];
    for b in 0..4 {
        c[b * q1 + q1 - 1] = shift[b];
    }
    let mut y = m.clone();
    y.relevance.qb = Some(c);
    let mut z = m.clone();
    for b in 0..4 {
        z.relevance.bb[b] += shift[b];
    }
    for t in 0..seq.len() {
        let (a, b) = (
            y.scores(&seq, t, &y.relevance),
            z.scores(&seq, t, &z.relevance),
        );
        assert!(a.iter().zip(&b).all(|(p, q)| (p - q).abs() < 1e-12));
    }
}
