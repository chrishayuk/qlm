//! Engine contracts that do not need the Python reference (see python/tests for parity).

use qlm_wgraph::{
    bench_data, count_lift, count_lift_parallel, py_sum, story_probs_many, Features, Graph, Op,
    Predict, Program, ValueKind,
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
fn operation_names_refuse_at_the_first_excess_distinct_type() {
    use qlm_wgraph::{try_count_lift, LiftTable, StateError};
    // Four original names and four new names per operation, including pN and pNb.
    let mut ops: Vec<_> = (0..16_384)
        .map(|i| Op::new(&format!("q{i}"), &format!("k{i}"), ValueKind::Word))
        .collect();
    let lifts = vec![LiftTable::default(); ops.len()];
    let full = StateError::Budget("type names");
    assert!(
        matches!(Program::try_new(&ops,lifts.clone(),vec![],0,false,Predict::Final),Err(e) if e==full)
    );
    assert!(
        matches!(Graph::try_new(&ops,lifts.clone(),vec![],0,false,Predict::Final),Err(e) if e==full)
    );
    assert!(matches!(
        Program::try_new(&ops, vec![], vec![], 0, false, Predict::Final),
        Err(StateError::Malformed(_))
    ));
    ops.pop();
    let lifts = &lifts[..ops.len()];
    for mode in [false, true] {
        assert!(
            matches!(try_count_lift(&[],&ops,lifts,"w","new",&[],0,false,mode),Err(e) if e==full)
        );
        assert!(try_count_lift(&[], &ops, lifts, "w", "k1", &[], 0, false, mode).is_ok());
    }
    ops[0].q = "w".into();
    let mut graph = Graph::try_new(&ops, lifts.to_vec(), vec![], 0, false, Predict::Final).unwrap();
    let before = graph.types.len();
    assert_eq!(
        graph.types.try_pair("fresh", "different"),
        Err(full.clone())
    );
    assert_eq!(graph.types.len(), before);
    assert_eq!(graph.types.get("fresh"), None);
    assert_eq!(
        graph.types.try_pair("fresh", "fresh"),
        Ok((u16::MAX, u16::MAX))
    );
    assert_eq!(graph.types.try_pair("w", "fresh"), Ok((0, u16::MAX)));
    assert_eq!(graph.types.try_pair("overflow", "fresh"), Err(full));
}
