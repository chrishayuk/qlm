use qlm_block::exact::Preceding;
use qlm_block::reads::{walk::*, Address};
use qlm_block::select::Decay;
use qlm_block::spell::remembered::{Sequences, Typed};
use qlm_block::state::*;

fn fixture() -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 8,
        max_dense_values: 48,
    });
    let t = g.declare_dense("row", 2).unwrap();
    for (i, w) in [1, 2, 0, 2, 0, 1, 2].into_iter().enumerate() {
        g.add(w);
        if i > 0 {
            let rel = g.types.id(sequence::PRECEDES);
            g.add_edge(i - 1, rel, i, 1.).unwrap();
        }
        g.set_provenance(
            i,
            Provenance {
                mode: if i == 3 {
                    Mode::Statistical
                } else {
                    Mode::Observed
                },
                by: None,
                op: String::new(),
            },
        )
        .unwrap();
        g.set_dense(i, t, &[i as f64, 1.]).unwrap();
    }
    g
}

#[test]
fn typed_scores_preserve_candidate_identity_and_refuse_ambiguous_rows() {
    let mut g = fixture();
    let t = g.types.get("row").unwrap();
    let kind = g.declare_dense("length", 1).unwrap();
    let data = g.declare_dense("key.2", 2).unwrap();
    for n in [1, 4, 5] {
        g.set_dense(n, kind, &[2.]).unwrap();
        g.set_dense(n, data, &[(n == 4) as u8 as f64, 0.]).unwrap();
    }
    let candidates = Sequences {
        length: kind,
        rows: "key.",
    };
    assert_eq!(candidates.groups(&g).unwrap(), vec![vec![1, 5], vec![4]]);
    // Equal numbers with different bits are different rows.
    g.set_dense(5, data, &[-0., 0.]).unwrap();
    assert_eq!(
        candidates.occurrences(&g).unwrap(),
        vec![vec![(1, 1)], vec![(4, 4)], vec![(5, 5)]]
    );
    g.set_dense(5, data, &[0., 0.]).unwrap();
    let a = Typed { candidates, row: t };
    assert_eq!(a.scores(&g, 1).unwrap(), vec![(1, 1.), (4, 1.)]);
    assert_eq!(a.scores(&g, 0).unwrap(), vec![(4, 1.), (1, 0.)]);
    // three groups for a row of two scores
    g.set_dense(5, data, &[2., 0.]).unwrap();
    assert!(a.scores(&g, 0).is_err());
    g.set_dense(5, data, &[0., 0.]).unwrap();
    g.set_dense(5, kind, &[3.]).unwrap();
    assert!(a.scores(&g, 0).is_err());
}

#[test]
fn bounded_walk_combines_after_expanding_excluded_intermediates() {
    let mut g = fixture();
    let r = g.types.id("r");
    for (x, y, w) in [(0, 1, 0.5), (0, 2, 0.125), (1, 2, 1.), (1, 0, 1.)] {
        g.add_edge(x, r, y, w).unwrap();
    }
    let a = Walk {
        starts: &[0],
        exclude: &[0, 1],
        second: Some(0.5),
        relations: Relations::Only(&[r]),
        through: None,
        scoring: EdgeScore::Weight,
    };
    assert_eq!(a.scores(&g, 0).unwrap(), vec![(2, 0.25)]);
    assert_eq!(
        Walk { second: None, ..a }.scores(&g, 0).unwrap(),
        vec![(2, 0.125)]
    );
    assert!(Walk { starts: &[99], ..a }.scores(&g, 0).is_err());
    assert!(Walk {
        second: Some(f64::NAN),
        ..a
    }
    .scores(&g, 0)
    .is_err());
}

#[test]
fn equal_values_do_not_collapse_distinct_mentions_or_versions() {
    let mut g = fixture();
    let mut add = |kind| {
        g.add_node(
            kind,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: String::new(),
            },
        )
        .unwrap()
    };
    let owner = add(NodeKind::Entity);
    let a = add(NodeKind::Quantity);
    let b = add(NodeKind::Quantity);
    let old = add(NodeKind::Event);
    let current = add(NodeKind::Event);
    let result = add(NodeKind::Result);
    let value = g.types.id("value");
    for n in [a, b, result] {
        g.set_attr(n, value, qlm_alu::Value::int(3)).unwrap();
    }
    let mentions = g.types.id("mentions");
    let version = g.types.id("version");
    let previous = g.types.id("previous");
    let committed = g.types.id("committed");
    for (from, rel, to) in [
        (0, mentions, a),
        (1, mentions, b),
        (owner, version, current),
        (current, previous, old),
        (current, committed, result),
    ] {
        g.add_edge(from, rel, to, 1.).unwrap();
    }
    let three = qlm_alu::Value::int(3);
    assert_eq!(g.with_attr(value, &three), [a, b, result]);
    for (start, rel, next) in [
        (0, mentions, a),
        (1, mentions, b),
        (owner, version, current),
        (current, previous, old),
        (current, committed, result),
    ] {
        let reached: Vec<_> = g.outgoing(start).of(rel).map(|e| e.dst).collect();
        assert_eq!(reached, [next]);
    }
    let walk = Walk {
        starts: &[owner],
        exclude: &[],
        second: Some(0.5),
        relations: Relations::Only(&[version, previous, committed]),
        through: None,
        scoring: EdgeScore::Weight,
    };
    assert_eq!(
        walk.scores(&g, owner).unwrap(),
        vec![(current, 1.), (old, 0.5), (result, 0.5)]
    );
}

#[test]
fn equal_destinations_retain_each_edge_and_excluded_intermediate() {
    let mut g = fixture();
    let r = g.types.id("role");
    for (a, b, w) in [(0, 1, 1.), (0, 2, 2.), (1, 3, 3.), (2, 3, 4.), (2, 3, 4.)] {
        g.add_edge(a, r, b, w).unwrap();
    }
    let mut walk = Walk {
        starts: &[0],
        exclude: &[1, 2],
        second: Some(0.5),
        relations: Relations::Only(&[r]),
        through: None,
        scoring: EdgeScore::Weight,
    };
    let paths = walk.paths(&g, 5).unwrap();
    assert_eq!(
        paths
            .iter()
            .map(|p| (p.start, p.first.dst(), p.destination(), p.weight))
            .collect::<Vec<_>>(),
        [(0, 1, 3, 1.5), (0, 2, 3, 4.), (0, 2, 3, 4.)]
    );
    assert!(!std::ptr::eq(
        paths[1].second.unwrap().edge,
        paths[2].second.unwrap().edge
    ));
    let (scores, witnesses) = walk
        .scores_with(&g, vec![], |out, p| {
            out.push((p.first.dst(), p.weight, p.second.unwrap().edge));
            Ok(())
        })
        .unwrap();
    assert_eq!(scores, [(3, 4.)]);
    assert_eq!(witnesses.len(), 3);
    for ((via, w, edge), p) in witnesses.iter().zip(&paths) {
        assert_eq!((*via, *w), (p.first.dst(), p.weight));
        assert!(std::ptr::eq(*edge, p.second.unwrap().edge));
    }
    let limited = walk.scores_with(&g, 0, |count, _| {
        *count += 1;
        if *count > 2 {
            return Err(StateError::Budget("support"));
        }
        Ok(())
    });
    assert_eq!(limited, Err(StateError::Budget("support")));
    assert_eq!(walk.scores(&g, 0).unwrap(), [(3, 4.)]);
    assert!(matches!(
        walk.paths(&g, 4),
        Err(StateError::Budget("walk paths"))
    ));
    walk.starts = &[99];
    assert!(walk.paths(&g, 5).is_err());
}

/// A graph of one holder with versioned relations: holder --slot/<class>--> version --value_of--> value, each
/// version carrying its revision as the attribute `revision`. Returns (graph, holder, [(version, value)]).
fn versioned(revisions: &[(u32, i64)]) -> (Graph, NodeId, Vec<(NodeId, NodeId)>) {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 16,
        max_edges: 8,
        max_dense_values: 0,
    });
    let prov = Provenance {
        mode: Mode::Observed,
        by: None,
        op: String::new(),
    };
    let holder = g.add_node(NodeKind::Entity, prov.clone()).unwrap();
    let revision = g.types.id("revision");
    let value_of = g.types.id("value_of");
    let mut out = vec![];
    for &(class, r) in revisions {
        let version = g.add_node(NodeKind::Event, prov.clone()).unwrap();
        let value = g.add_node(NodeKind::Entity, prov.clone()).unwrap();
        g.set_attr(version, revision, qlm_alu::Value::int(r))
            .unwrap();
        let slot = g.types.id(&format!("slot/{class}"));
        // the selected edge's weight is a confidence, deliberately unrelated to the revision
        g.add_edge(holder, slot, version, 0.125).unwrap();
        g.add_edge(version, value_of, value, 1.).unwrap();
        out.push((version, value));
    }
    (g, holder, out)
}

/// Reads `holder`'s versions through their value edges, over rows prepared from this state of the graph.
fn through_versions<T>(
    g: &Graph,
    holder: NodeId,
    scoring: EdgeScore,
    read: impl FnOnce(&Walk<'_>) -> T,
) -> T {
    let mut rows = NumberedRows::new(g, "slot/");
    rows.prepare(holder, |_, _| Ok::<_, StateError>(()))
        .unwrap();
    let kept = Default::default();
    read(&Walk {
        starts: &[holder],
        exclude: &[],
        second: None,
        relations: Relations::Prepared(&rows, &kept),
        through: Some(Relations::Only(&[g.types.get("value_of").unwrap()])),
        scoring,
    })
}

#[test]
fn a_reified_hop_reads_recency_from_the_version_node_not_the_edge_weight() {
    let (mut g, holder, vs) = versioned(&[(0, 1), (1, 3)]);
    let revision = g.types.id("revision");
    let recency = EdgeScore::Recency {
        decay: Decay::PerStep(0.5),
        clock: revision,
    };
    let scores = |g: &Graph| through_versions(g, holder, recency, |w| w.scores(g, holder).unwrap());
    // newest revision 3: age 0 for the second version, age 2 for the first
    assert_eq!(scores(&g), [(vs[1].1, 1.), (vs[0].1, 0.25)]);
    // the path keeps the version node it read through
    let read: Vec<_> = through_versions(&g, holder, recency, |walk| {
        (walk.paths(&g, 8).unwrap().iter())
            .map(|p| (p.first.relation_node(), p.destination()))
            .collect()
    });
    assert_eq!(read, [(Some(vs[0].0), vs[0].1), (Some(vs[1].0), vs[1].1)]);
    // LI-8: a confidence edit leaves the recency order unchanged ...
    let slot1 = g.types.id("slot/1");
    g.remove_edges(holder, slot1).unwrap();
    g.add_edge(holder, slot1, vs[1].0, 0.75).unwrap();
    assert_eq!(scores(&g), [(vs[1].1, 1.), (vs[0].1, 0.25)]);
    // ... and a revision edit reorders it, with every weight unchanged
    g.set_attr(vs[0].0, revision, qlm_alu::Value::int(5))
        .unwrap();
    assert_eq!(scores(&g), [(vs[0].1, 1.), (vs[1].1, 0.25)]);
}

#[test]
fn a_reached_node_without_an_exact_clock_is_refused() {
    let (mut g, holder, vs) = versioned(&[(0, 1), (1, 2)]);
    let revision = g.types.id("revision");
    let missing = g.types.id("no-such-clock");
    let refused = |g: &Graph, clock| {
        let decay = Decay::PerStep(0.5);
        let recency = EdgeScore::Recency { decay, clock };
        let read = through_versions(g, holder, recency, |walk| walk.scores(g, holder));
        read == Err(StateError::Malformed("walk clock"))
    };
    assert!(refused(&g, missing));
    for bad in [qlm_alu::Value::int(-1), qlm_alu::Value::Bool(true)] {
        g.set_attr(vs[1].0, revision, bad).unwrap();
        assert!(refused(&g, revision));
    }
}

#[test]
fn a_reified_hop_contributes_once_per_value_edge_with_the_selected_edge_score() {
    let (mut g, holder, vs) = versioned(&[(0, 1)]);
    let value_of = g.types.id("value_of");
    let extra = vs[0].1 + 1;
    let extra = {
        let n = g
            .add_node(
                NodeKind::Entity,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: String::new(),
                },
            )
            .unwrap();
        assert_eq!(n, extra);
        n
    };
    g.add_edge(vs[0].0, value_of, extra, 1.).unwrap();
    let scores = |g: &Graph| {
        through_versions(g, holder, EdgeScore::Weight, |walk| {
            walk.scores(g, holder).unwrap()
        })
    };
    assert_eq!(scores(&g), [(vs[0].1, 0.125), (extra, 0.125)]);
    // a version with no value edge contributes nothing (a retired version keeps its node, not its value)
    g.remove_edges(vs[0].0, value_of).unwrap();
    assert!(scores(&g).is_empty());
}

#[test]
fn preceding_tokens_are_nearest_first_and_a_pending_position_follows_the_last() {
    let mut g = fixture();
    let two = Preceding { most: 2 };
    assert_eq!(two.scores(&g, 4).unwrap(), [(3, 0.), (2, -1.)]);
    assert_eq!(two.scores(&g, 1).unwrap(), [(0, 0.)]);
    assert!(two.scores(&g, 0).unwrap().is_empty());
    assert!(Preceding { most: 0 }.scores(&g, 4).unwrap().is_empty());
    assert_eq!(two.scores(&g, 99), Err(StateError::NoNode(99)));
    let provenance = Provenance {
        mode: Mode::Statistical,
        by: None,
        op: String::new(),
    };
    let entity = g.add_node(NodeKind::Entity, provenance.clone()).unwrap();
    let sentence = g.add_node(NodeKind::Sentence, provenance.clone()).unwrap();
    for elsewhere in [entity, sentence] {
        assert_eq!(
            two.scores(&g, elsewhere),
            Err(StateError::Malformed("expected Token or Result query")),
            "a node with no place in the text"
        );
    }
    let at = g.add_node(NodeKind::Result, provenance).unwrap();
    assert_eq!(two.scores(&g, at).unwrap(), [(6, 0.), (5, -1.)]);
    let rel = g.types.id(sequence::PRECEDES);
    g.remove_edges(0, rel).unwrap();
    assert!(matches!(two.scores(&g, at), Err(StateError::Malformed(_))));
}

#[test]
fn the_heaviest_path_to_each_destination_or_a_refusal_of_all() {
    let scores = heaviest(4096, |send| {
        send(4095, -1.)?;
        send(64, -2.)?;
        send(64, -1.)?;
        send(63, -1.)
    })
    .unwrap();
    assert_eq!(
        scores.into_iter().collect::<Vec<_>>(),
        [(63, -1.), (64, -1.), (4095, -1.)]
    );
    assert!(heaviest(0, |_| Ok(())).unwrap().is_empty());
    let second = |destination, weight| {
        heaviest(2, |send| {
            send(0, 1.)?;
            send(destination, weight)
        })
    };
    assert_eq!(
        second(2, 1.),
        Err(StateError::Malformed("unknown walk target"))
    );
    assert_eq!(second(1, f64::NAN), Err(StateError::Weight));
    let stopped = heaviest(2, |send| {
        send(1, 1.)?;
        Err(StateError::Budget("walk paths"))
    });
    assert_eq!(stopped, Err(StateError::Budget("walk paths")));
}

#[test]
fn repeated_walk_starts_preserve_order_charges_and_retry() {
    let mut g = fixture();
    let r = g.types.id("visit");
    for (a, b) in [(0, 1), (0, 1), (1, 2)] {
        g.add_edge(a, r, b, 0.5).unwrap();
    }
    let walk = Walk {
        starts: &[0, 0],
        exclude: &[1],
        second: Some(0.5),
        relations: Relations::Only(&[r]),
        through: None,
        scoring: EdgeScore::Weight,
    };
    assert!(matches!(
        walk.paths(&g, 7),
        Err(StateError::Budget("walk paths"))
    ));
    let paths = walk.paths(&g, 8).unwrap();
    assert_eq!(paths.len(), 4);
    let mut seen = 0;
    let aborted = walk.scores_with(&g, vec![], |support, path| {
        seen += 1;
        support.push(path.weight);
        if seen == 3 {
            return Err(StateError::Budget("observer"));
        }
        Ok(())
    });
    assert!(matches!(aborted, Err(StateError::Budget("observer"))));
    assert_eq!(seen, 3);
    let (scores, support) = walk
        .scores_with(&g, vec![], |support, p| {
            support.push(p);
            Ok(())
        })
        .unwrap();
    assert_eq!(scores, vec![(2, 0.125)]);
    assert_eq!(support.len(), paths.len());
    assert!(!std::ptr::eq(paths[0].first.edge, paths[1].first.edge));
    let originals: Vec<_> = g.outgoing(0).of(r).collect();
    for (i, p) in support.iter().enumerate() {
        assert!(std::ptr::eq(p.first.edge, originals[i % 2]));
        assert!(std::ptr::eq(p.first.edge, paths[i % 2].first.edge));
        assert!(std::ptr::eq(
            p.second.unwrap().edge,
            paths[0].second.unwrap().edge
        ));
        assert_eq!(p.weight.to_bits(), 0.125f64.to_bits());
    }
}

#[test]
fn observer_refusal_precedes_second_row_validation() {
    let mut g = fixture();
    let r = g.types.id("visit");
    let clock = g.types.id("walk-time");
    g.set_attr(1, clock, qlm_alu::Value::int(0)).unwrap();
    g.add_edge(0, r, 1, 1.).unwrap();
    g.add_edge(1, r, 2, 1.).unwrap();
    let walk = Walk {
        starts: &[0],
        exclude: &[],
        second: Some(1.),
        relations: Relations::Only(&[r]),
        through: None,
        scoring: EdgeScore::Recency {
            decay: Decay::PerStep(0.5),
            clock,
        },
    };
    assert!(matches!(
        walk.scores_with(&g, (), |_, _| Err(StateError::Budget("stop"))),
        Err(StateError::Budget("stop"))
    ));
    assert!(matches!(
        walk.paths(&g, 1),
        Err(StateError::Malformed("walk clock"))
    ));
}

#[test]
fn a_repoint_changes_only_its_own_repeated_witness() {
    let mut g = fixture();
    let a = g.types.id("left");
    let b = g.types.id("right");
    g.add_edge(0, a, 1, 1.).unwrap();
    g.add_edge(0, b, 1, 1.).unwrap();
    let walk = Walk {
        starts: &[0, 0],
        exclude: &[],
        second: None,
        relations: Relations::Only(&[a, b]),
        through: None,
        scoring: EdgeScore::Weight,
    };
    let read = |graph: &Graph| {
        walk.scores_with(graph, vec![], |seen, path| {
            seen.push((
                path.first.edge.rel,
                path.destination(),
                path.weight.to_bits(),
            ));
            Ok(())
        })
        .unwrap()
    };
    let before = read(&g);
    assert_eq!(before.0, [(1, 1.)]);
    g.remove_edges(0, b).unwrap();
    g.add_edge(0, b, 2, 1.).unwrap();
    let changed = read(&g);
    assert_eq!(changed.0, [(1, 1.), (2, 1.)]);
    for (i, w) in changed.1.iter().enumerate() {
        if i % 2 == 0 {
            assert_eq!(w, &before.1[i])
        } else {
            assert_eq!(*w, (b, 2, 1f64.to_bits()))
        }
    }
    g.remove_edges(0, b).unwrap();
    assert_eq!(read(&g).1.len(), 2);
    g.add_edge(0, b, 1, 1.).unwrap();
    assert_eq!(read(&g), before);
}
