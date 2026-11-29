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
            let mut m = synth::model(synth::Sizes::SMALL, mem, 21);
            if v2 {
                m.memory = Some(m.memory.take().unwrap().v2());
            }
            out.push(m);
        }
    }
    out
}

fn policies(m: &Model) -> Vec<Policy> {
    let mut s = 5u64;
    let other = Relevance {
        m: (0..m.address.q1 * m.address.q1)
            .map(|_| synth::lcg(&mut s))
            .collect(),
        bb: [0.0, 0.1, -0.1, 0.2],
    };
    vec![Policy::Threshold, Policy::Matched(other)]
}

#[test]
fn every_mode_predicts_identically() {
    for m in models() {
        for pol in policies(&m) {
            for k in 0..6 {
                let seq = synth::sentence(3 + 7 * k, m.v, 40 + k as u64);
                let full = m.run(&seq, &pol);
                let fast = m.execute(&seq, &pol, Mode::Fast);
                let insp = m.execute(&seq, &pol, Mode::Inspect);
                let repl = m.execute(&seq, &pol, Mode::Replay);
                assert_eq!(fast.logp, full.logp);
                assert_eq!(insp.logp, full.logp);
                assert_eq!(repl.logp, full.logp);
                assert!(fast.trace.is_none());
                let it = insp.trace.unwrap();
                assert!(
                    !it.replayable()
                        && it.routes == full.routes
                        && it.act == full.act
                        && it.x == full.x
                );
                assert!(repl.trace.unwrap().replayable());
            }
        }
    }
}

#[test]
fn a_session_reproduces_full_prefix_execution_bit_for_bit() {
    for m in models() {
        for pol in policies(&m) {
            for (k, n) in [5usize, 20, 60, 300].into_iter().enumerate() {
                let seq = synth::sentence(n, m.v, 90 + k as u64);
                let full = m.run(&seq, &pol);
                let mut sess = Session::new(&m, pol.clone()).unwrap();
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
    let m = synth::model(synth::Sizes::SMALL, true, 1);
    assert!(Session::new(&m, Policy::Explicit(vec![])).is_err());
    // a partially scored session never reports a loss
    let mut s = Session::new(&m, Policy::Threshold).unwrap();
    s.push(3);
    s.push_unscored(4);
    let lp = s.push(5);
    assert!(lp.is_finite());
    assert_eq!(s.total_logp(), None);
    assert_eq!(s.unscored(), 1);
    assert!(s.history().iter().flatten().all(|(_, l)| l.is_finite()));
}

#[test]
#[should_panic(expected = "Replay-mode trace")]
fn an_inspect_trace_cannot_be_replayed() {
    let m = synth::model(synth::Sizes::SMALL, true, 2);
    let seq = synth::sentence(12, m.v, 3);
    let tr = m
        .execute(&seq, &Policy::Threshold, Mode::Inspect)
        .trace
        .unwrap();
    m.replay(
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
                    let x = synth::lcg(&mut s);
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
fn read_budget_and_window_diagnostics() {
    let m = synth::model(synth::Sizes::SMALL, false, 21);
    let seq = synth::sentence(40, m.v, 7);
    let base = m.run(&seq, &Policy::Threshold);
    // a window covering the whole prefix and the fitted budget change nothing
    let mut w = m.clone();
    w.window = Some(1000);
    assert_eq!(w.run(&seq, &Policy::Threshold).logp, base.logp);
    // a window of k: every read is within k candidates of the current node
    for k in [1usize, 3, 8] {
        w.window = Some(k);
        for (t, r) in w.routes(&seq, &Policy::Threshold).iter().enumerate() {
            assert!(
                r.iter().all(|s| s.node < t - 1 && t - 1 - s.node <= k),
                "t {t} k {k}"
            );
        }
    }
    // a larger budget reads a superset in rank order (the first `top` slots' nodes agree)
    let mut b = m.clone();
    b.top = usize::MAX;
    for (r4, ra) in m
        .routes(&seq, &Policy::Threshold)
        .iter()
        .zip(b.routes(&seq, &Policy::Threshold))
    {
        assert!(ra.len() >= r4.len());
        assert!(r4.iter().zip(&ra).all(|(a, c)| a.node == c.node));
    }
}

#[test]
fn weighting_diagnostics() {
    let m = synth::model(synth::Sizes::SMALL, false, 21);
    let seq = synth::sentence(30, m.v, 9);
    let base = m.routes(&seq, &Policy::Threshold);
    let mut u = m.clone();
    u.weighting = Weighting::UnitSum;
    for (r, b) in u.routes(&seq, &Policy::Threshold).iter().zip(&base) {
        // same nodes, unit mass
        assert_eq!(
            r.iter().map(|s| s.node).collect::<Vec<_>>(),
            b.iter().map(|s| s.node).collect::<Vec<_>>()
        );
        if !r.is_empty() {
            assert!((r.iter().map(|s| s.weight).sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
    let mut d = m.clone();
    d.weighting = Weighting::Softmax { temp: 1.0 };
    d.top = usize::MAX;
    for (t, r) in d.routes(&seq, &Policy::Threshold).iter().enumerate() {
        // every candidate (j < t - 1), unit mass, positive weights
        assert_eq!(r.len(), t.saturating_sub(1), "t {t}");
        if !r.is_empty() {
            assert!((r.iter().map(|s| s.weight).sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(r.iter().all(|s| s.weight > 0.0));
        }
    }
}

#[test]
fn self_and_start_candidates() {
    let m = synth::model(synth::Sizes::SMALL, false, 21);
    let seq = synth::sentence(20, m.v, 4);
    let mut d = m.clone();
    d.weighting = Weighting::Softmax { temp: 1.0 };
    d.top = usize::MAX;
    let base = d.routes(&seq, &Policy::Threshold);
    let mut e = d.clone();
    e.read_self = true;
    e.read_start = true;
    for (t, r) in e.routes(&seq, &Policy::Threshold).iter().enumerate() {
        if t == 0 {
            assert!(r.is_empty());
            continue;
        }
        // earlier words, self (node t - 1) and START, unit mass
        assert_eq!(r.len(), base[t].len() + 2, "t {t}");
        assert!(r.iter().any(|s| s.node == t - 1));
        assert!(r.iter().any(|s| s.node == START_NODE));
        assert!((r.iter().map(|s| s.weight).sum::<f64>() - 1.0).abs() < 1e-12);
    }
    // the model runs (START reads its own row), and the read graph's objective is its own loss
    let run = e.run(&seq, &Policy::Threshold);
    assert!(run.logp.iter().all(|x| x.is_finite()));
    let g = ReadGraph::build(&e, std::slice::from_ref(&seq), &Policy::Threshold).unwrap();
    let v0: Vec<f64> = (0..e.embed.rows()).flat_map(|k| e.embed.row(k)).collect();
    let f = g.objective(&v0, &v0, 0.0).0;
    let nats = -run.logp.iter().sum::<f64>();
    assert!((f - nats).abs() <= 1e-10 * nats.abs(), "{f} vs {nats}");
}
