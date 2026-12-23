//! Engine contracts that do not need the Python reference (see python/tests for parity).

use qlm_wgraph::{
    bench_data, count_lift, count_lift_parallel, py_sum, story_probs_many, Features, Graph,
    LiftTable, Op, Predict, Program, ValueKind,
};

#[test]
fn py_sum_matches_cpython() {
    // Values printed by CPython 3.12: sum([0.1]*10), sum([1e16, 1.0, -1e16]), sum([0.1, 0.2, 0.3]).
    assert_eq!(py_sum(vec![0.1; 10]), 1.0);
    assert_eq!(py_sum(vec![1e16, 1.0, -1e16]), 1.0);
    assert_eq!(py_sum(vec![0.1, 0.2, 0.3]), 0.6);
    assert_eq!(py_sum(Vec::<f64>::new()), 0.0);
}

#[test]
fn write_bounds_and_discarded_mass() {
    let mut g = Graph::new(&[], vec![], vec![0; 10], 10, false, Predict::Final);
    for t in 0..3 {
        g.add(t);
    }
    let t = g.types.id("x");
    // 20 values of weight 0.1 (total 2): scaled by 1/2, the top 16 kept, the rest discarded.
    let vals: Features = (0..20).map(|v| (v, 0.1)).collect();
    g.write(0, t, &vals).unwrap();
    let f = g.features(0, "x");
    assert_eq!(f.len(), 16);
    assert!(f.values().all(|&w| (w - 0.05).abs() < 1e-15));
    assert!((g.discarded(0, "x") - 0.2).abs() < 1e-12);
    // Weak evidence stays weak: a single write of 0.3 is not scaled up.
    let t2 = g.types.id("y");
    g.write(1, t2, &[(5, 0.3)].into_iter().collect()).unwrap();
    assert_eq!(g.features(1, "y").get(&5), Some(&0.3));
    // Below the prune threshold: dropped, its mass recorded.
    let t3 = g.types.id("z");
    g.write(2, t3, &[(1, 0.005)].into_iter().collect()).unwrap();
    assert!(g.features(2, "z").is_empty());
    assert!((g.discarded(2, "z") - 0.005).abs() < 1e-15);
}

fn program(c: &bench_data::Corpus) -> std::sync::Arc<Program> {
    let l1 = count_lift(&c.stories[..20], &[], &[], "w", "w", &c.cls, c.end, false);
    let op = Op::new("w", "w", ValueKind::Successor);
    let l2 = count_lift(
        &c.stories[..20],
        std::slice::from_ref(&op),
        std::slice::from_ref(&l1),
        "p1",
        "p1b",
        &c.cls,
        c.end,
        false,
    );
    Program::new(
        &[op, Op::new("p1", "p1b", ValueKind::Word)],
        vec![l1, l2],
        c.cls.clone(),
        c.end,
        false,
        Predict::Final,
    )
}

#[test]
fn parallel_scoring_is_identical_to_sequential() {
    let c = bench_data::corpus(3, 40, 8, 600);
    let prog = program(&c);
    let flat = c.flat();
    let par = story_probs_many(&prog, &flat[20..], &c.p_uni);
    let seq: Vec<Vec<f64>> = flat[20..]
        .iter()
        .map(|t| Graph::from_program(prog.clone()).story_probs(t, &c.p_uni))
        .collect();
    assert_eq!(par, seq);
}

#[test]
fn parallel_lift_counting_is_deterministic_and_close() {
    let c = bench_data::corpus(5, 30, 8, 600);
    let a = count_lift_parallel(&c.stories, &[], &[], "w", "w", &c.cls, c.end, false);
    let b = count_lift_parallel(&c.stories, &[], &[], "w", "w", &c.cls, c.end, false);
    let s = count_lift(&c.stories, &[], &[], "w", "w", &c.cls, c.end, false);
    assert_eq!(a.map, b.map);
    assert!(a.map.keys().eq(s.map.keys()));
    for (k, v) in &s.map {
        assert!((a.map[k] - v).abs() / v < 1e-12);
    }
}

#[test]
fn distributions_sum_to_one_and_are_causal() {
    let c = bench_data::corpus(9, 30, 8, 300);
    let prog = program(&c);
    let toks = &c.flat()[25];
    let mut g = Graph::from_program(prog.clone());
    for (i, &t) in toks.iter().enumerate() {
        if i > 0 {
            let d = g.dist(&c.p_uni);
            let total: f64 = (0..c.p_uni.len()).map(|y| d.prob(y as i64, &c.p_uni)).sum();
            assert!((total - 1.0).abs() < 1e-9, "position {i}: sums to {total}");
        }
        g.add(t);
    }
    // Causal: changing the story's last tokens leaves earlier probabilities unchanged.
    let mut other = toks.clone();
    let n = other.len();
    for x in &mut other[n - 5..] {
        *x = (*x + 7) % c.end;
    }
    let a = Graph::from_program(prog.clone()).story_probs(toks, &c.p_uni);
    let b = Graph::from_program(prog).story_probs(&other, &c.p_uni);
    assert_eq!(a[..n - 5], b[..n - 5]);
}

#[test]
fn empty_graph_predicts_the_unigram() {
    let c = bench_data::corpus(1, 4, 3, 200);
    for predict in [Predict::Final, Predict::All, Predict::Identity] {
        let mut g = Graph::new(
            &[Op::new("w", "w", ValueKind::Successor)],
            vec![Default::default()],
            c.cls.clone(),
            c.end,
            false,
            predict,
        );
        let d = g.dist(&c.p_uni);
        assert!(d.explicit.is_empty() && d.rest == 1.0);
    }
}

#[test]
fn tracing_does_not_change_computation() {
    let c = bench_data::corpus(11, 30, 8, 500);
    let prog = program(&c);
    for toks in &c.flat()[20..25] {
        let plain = Graph::from_program(prog.clone()).story_probs(toks, &c.p_uni);
        let mut g = Graph::from_program(prog.clone());
        g.tracing = true;
        let traced = g.story_probs(toks, &c.p_uni);
        assert_eq!(
            plain, traced,
            "probabilities must be bit-identical with tracing on"
        );
        let t = g.take_trace();
        assert!(!t.is_empty() && t.iter().all(|p| p.pass >= 1 && p.pass <= 2));
        // what was read sums to the write's input mass
        for p in &t {
            if p.total > 0.0 {
                let read: f64 = p.read.iter().map(|r| r.2).sum();
                assert!(
                    (read - p.strength).abs() < 1e-9,
                    "read weights sum to the strength"
                );
            }
        }
    }
}

#[test]
fn all_passes_accumulate_only_for_the_current_prediction() {
    let ops = [
        Op::new("w", "w", ValueKind::Word),
        Op::new("w", "w", ValueKind::Word),
    ];
    let first = LiftTable {
        map: [((0, 1), 3.), ((0, 2), 2.)].into_iter().collect(),
    };
    let last = LiftTable {
        map: [((0, 2), 5.), ((0, 3), 4.)].into_iter().collect(),
    };
    let mut g = Graph::new(&ops, vec![first, last], vec![], 3, true, Predict::All);
    for tok in [1, 2, 3, 0] {
        g.add(tok);
    }
    let prior = [0.25; 4];
    // run always returns the last pass. The middle node occurs in
    // both passes and contributes 1 + 4 to its successor, token 3.
    assert_eq!(g.run(), [(1, 4.), (2, 3.)]);
    for (mode, mass, denominator) in [
        (Predict::All, vec![(2, 2.), (3, 5.), (0, 3.)], 11.),
        (Predict::Final, vec![(3, 4.), (0, 3.)], 8.),
        (Predict::All, vec![(2, 2.), (3, 5.), (0, 3.)], 11.),
    ] {
        g.predict = mode;
        g.tracing = true;
        let d = g.dist(&prior);
        assert_eq!(d.rest, 1. / denominator);
        assert_eq!(
            d.explicit.into_iter().collect::<Vec<_>>(),
            mass.into_iter()
                .map(|(t, w)| (t, w / denominator + d.rest * 0.25))
                .collect::<Vec<_>>()
        );
        let passes = g.take_trace();
        assert_eq!(passes.len(), 2);
        assert_eq!(passes[0].matches, [(0, 2.), (1, 1.)]);
        assert_eq!(passes[1].matches, [(1, 4.), (2, 3.)]);
    }
    g.add(1);
    let empty = g.dist(&prior);
    assert_eq!(empty.rest, 1.);
    assert!(empty.explicit.is_empty());
}
