use qlm_wgraph::{
    basics::{NodeId, TypeId},
    state::WriteWork,
    Graph, Mode, NodeKind, Predict, Provenance, StateBudgets, StateError,
};
fn graph() -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 10,
        max_edges: 32,
        max_dense_values: 0,
    });
    g
}
fn node(g: &mut Graph) -> NodeId {
    g.add_node(
        NodeKind::Event,
        Provenance {
            mode: Mode::Observed,
            by: None,
            op: String::new(),
        },
    )
    .unwrap()
}
fn check(g: &Graph, d: NodeId, rels: [TypeId; 2], seq: &[(TypeId, NodeId)]) {
    for r in rels {
        let expected: Vec<_> = seq.iter().filter(|e| e.0 == r).map(|x| x.1).collect();
        let got = g.incoming_sources(d, r);
        assert_eq!(got.len(), expected.len());
        assert!(got.eq(expected));
    }
    for mask in 0..4 {
        let a = (mask & 1 != 0).then_some(rels[0]);
        let b = (mask & 2 != 0).then_some(rels[1]);
        let filter = [a, b, None, a];
        let mut it = g.incoming_typed_visits(d, filter);
        for (i, &(r, s)) in seq.iter().enumerate() {
            assert_eq!(it.len(), seq.len() - i);
            assert_eq!(it.next(), Some(filter.contains(&Some(r)).then_some((r, s))));
        }
        assert_eq!(it.next(), None);
    }
    assert!(g.incoming_visits(d, []).eq(seq.iter().map(|_| None)));
}
#[test]
fn reverse_order_survives_mixed_commits_and_refusals() {
    // Commits, refused undo reservations and explicit aborts.
    let mut count = [0usize; 3];
    // Four insertion events, with two uses of one source. Vary the type of each independently.
    for i in 0..256usize {
        let order = [i % 4, i / 4 % 4, i / 16 % 4, i / 64];
        if (0..4).any(|x| !order.contains(&x)) {
            continue;
        }
        for flags in 0..16 {
            let mut g = graph();
            let d = node(&mut g);
            let src = [node(&mut g), node(&mut g), node(&mut g)];
            let rel = [g.types.id("x"), g.types.id("y")];
            let mut exp = vec![];
            for (j, k) in order.into_iter().enumerate() {
                let r = rel[(flags >> j) & 1];
                let s = src[k.saturating_sub(1)];
                g.add_edge(s, r, d, 1.).unwrap();
                exp.push((r, s));
                check(&g, d, rel, &exp);
            }
            let revision = g.mutation_revision();
            for limit in 0..=18u64 {
                for cut in 0..=4 {
                    let mut work = WriteWork::default();
                    let mut t = g.clone();
                    let mut flat = exp.clone();
                    let result = t.try_typed(limit, &mut work, |mut tx| {
                        // The second operation can remove several uses interleaved with other kinds.
                        for j in 0..3 {
                            if cut == j {
                                return Err(StateError::Malformed("deliberate abort"));
                            }
                            match j {
                                0 => tx
                                    .add_edge(src[0], rel[1], d, 1.)
                                    .map(|_| flat.push((rel[1], src[0])))?,
                                1 => {
                                    tx.remove_edges(src[0], rel[0])?;
                                    flat.retain(|e| *e != (rel[0], src[0]));
                                }
                                _ => tx
                                    .add_edge(src[0], rel[1], d, 1.)
                                    .map(|_| flat.push((rel[1], src[0])))?,
                            }
                            check(&tx, d, rel, &flat);
                        }
                        if cut == 3 {
                            return Err(StateError::Malformed("deliberate abort"));
                        }
                        Ok(())
                    });
                    match result {
                        Ok(()) => {
                            count[0] += 1;
                            check(&t, d, rel, &flat);
                        }
                        Err(ref err) => {
                            count[if matches!(err, StateError::Budget(_)) {
                                1
                            } else {
                                2
                            }] += 1;
                            check(&t, d, rel, &exp);
                            assert_eq!(t.mutation_revision(), revision);
                            assert_eq!(t.first_difference(&g, &|_| false), None);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(count, [3840, 10368, 22272]);
}
#[test]
fn region_close_reindexes_survivors_in_source_order() {
    let mut g = graph();
    let d = node(&mut g);
    let r = g.types.id("edge");
    let scope = g.open_remaining_region().unwrap();
    let a = node(&mut g);
    let b = node(&mut g);
    for s in [b, a] {
        g.add_edge(s, r, d, 1.).unwrap();
    }
    assert_eq!(g.incoming(d, r), [b, a]);
    let map = g.commit_region(&scope, &[a, b]).unwrap();
    assert_eq!(map.get(a), Some(a));
    assert_eq!(map.get(b), Some(b));
    assert_eq!(g.incoming(d, r), [a, b]);
}
