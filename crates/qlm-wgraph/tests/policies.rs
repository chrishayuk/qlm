use qlm_wgraph::policies::*;
use qlm_wgraph::*;

fn fixture() -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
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
    let candidates = TypedNodes::Sequences {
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
    assert_eq!(a.address(&mut g, 1).unwrap(), vec![(1, 1.), (4, 1.)]);
    assert_eq!(a.scores(&g, 0).unwrap(), vec![(4, 1.), (1, 0.)]);
    assert!(Typed {
        candidates: TypedNodes::All(kind),
        row: t
    }
    .scores(&g, 0)
    .is_err());
    g.set_dense(5, kind, &[3.]).unwrap();
    assert!(a.scores(&g, 0).is_err());
}

#[test]
fn kernels_and_windows() {
    let mut g = fixture();
    let t = g.types.get("row").unwrap();
    let a = Bilinear {
        query: Query::Dense(t),
        keys: Keys::Dense(t),
        candidates: Candidates::Successors {
            except: 0,
            modes: &[Mode::Observed],
        },
        bias: Bias::None,
        kernel: Kernel::NegSquaredDistance,
    };
    assert_eq!(a.address(&mut g, 6).unwrap(), vec![(5, -1.), (4, -4.)]);
    let m = Matrix::new(3, 2, vec![0., 0., 1., 2., 2., 3.]).unwrap();
    let b = Bilinear {
        query: Query::Vector(&[0.5, -1.]),
        keys: Keys::TokenTable(&m),
        candidates: Candidates::Sentences { end: 0, window: 2 },
        bias: Bias::Distance(&[0.25, 0.5]),
        kernel: Kernel::Dot,
    };
    assert_eq!(
        b.scores(&g, 6).unwrap(),
        vec![(0, -1.), (1, -1.5), (3, -1.75)]
    );
    assert!(Bilinear {
        bias: Bias::Distance(&[1.]),
        ..b
    }
    .scores(&g, 6)
    .is_err());
    let mut w = Vec::new();
    assert!(Kernel::Dot.score(&[0.], &[], &mut w).is_err());
    assert_eq!(
        Kernel::NegSquaredDistance.score(&[f64::MAX], &[0.], &mut w),
        Err(StateError::Weight)
    );
    let x: Vec<_> = (0..137).map(|i| i as f64).collect();
    let want: f64 = x.iter().map(|a| a * a).sum();
    assert_eq!(
        Kernel::NegSquaredDistance
            .score(&x, &[0.; 137], &mut w)
            .unwrap()
            .to_bits(),
        (-want).to_bits()
    );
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
        combine: Combine::Max,
        relations: Relations::Only(&[r]),
        through: None,
        scoring: EdgeScore::Weight,
    };
    assert_eq!(a.address(&mut g, 0).unwrap(), vec![(2, 0.25)]);
    assert_eq!(
        Walk {
            combine: Combine::Sum,
            ..a
        }
        .scores(&g, 0)
        .unwrap(),
        vec![(2, 0.375)]
    );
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
    let equal = HasValue {
        k: value,
        value: qlm_alu::Value::int(3),
    };
    assert_eq!(
        equal.address(&mut g, owner).unwrap(),
        vec![(a, 1.), (b, 1.), (result, 1.)]
    );
    for (start, rel, next) in [
        (0, mentions, a),
        (1, mentions, b),
        (owner, version, current),
        (current, previous, old),
        (current, committed, result),
    ] {
        assert_eq!(
            Follow { rel }.address(&mut g, start).unwrap(),
            vec![(next, 1.)]
        );
    }
    let walk = Walk {
        starts: &[owner],
        exclude: &[],
        second: Some(0.5),
        combine: Combine::Max,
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
        combine: Combine::Max,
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
    for (combine, expected) in [(Combine::Max, 4.), (Combine::Sum, 9.5)] {
        walk.combine = combine;
        let (scores, witnesses) = walk
            .scores_with(&g, vec![], |out, p| {
                out.push((p.first.dst(), p.weight, p.second.unwrap().edge));
                Ok(())
            })
            .unwrap();
        assert_eq!(scores, [(3, expected)]);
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
    }
    walk.combine = Combine::Max;
    assert_eq!(walk.scores(&g, 0).unwrap(), [(3, 4.)]);
    walk.combine = Combine::Sum;
    assert_eq!(walk.scores(&g, 0).unwrap(), [(3, 9.5)]);
    assert!(matches!(
        walk.paths(&g, 4),
        Err(StateError::Budget("walk paths"))
    ));
    walk.starts = &[99];
    assert!(walk.paths(&g, 5).is_err());
}

/// A graph of one holder with versioned relations: holder --slot/<class>--> version --value_of--> value, each
/// version carrying its revision as the attribute `revision`. Returns (graph, holder, [(version, value)]).
fn versioned(
    revisions: &[(u32, i64)],
) -> (Graph, basics::NodeId, Vec<(basics::NodeId, basics::NodeId)>) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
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

#[test]
fn a_reified_hop_reads_recency_from_the_version_node_not_the_edge_weight() {
    let (mut g, holder, vs) = versioned(&[(0, 1), (1, 3)]);
    let (revision, value_of) = (g.types.id("revision"), g.types.id("value_of"));
    let through = [value_of];
    let walk = Walk {
        starts: &[holder],
        exclude: &[],
        second: None,
        combine: Combine::Max,
        relations: Relations::Numbered("slot/"),
        through: Some(Relations::Only(&through)),
        scoring: EdgeScore::Recency {
            decay: decay::Decay::PerStep(0.5),
            clock: revision,
        },
    };
    // newest revision 3: age 0 for the second version, age 2 for the first
    assert_eq!(
        walk.scores(&g, holder).unwrap(),
        [(vs[1].1, 1.), (vs[0].1, 0.25)]
    );
    // the path keeps the version node it read through
    let paths = walk.paths(&g, 8).unwrap();
    let read: Vec<_> = paths
        .iter()
        .map(|p| (p.first.relation_node(), p.destination()))
        .collect();
    assert_eq!(read, [(Some(vs[0].0), vs[0].1), (Some(vs[1].0), vs[1].1)]);
    // LI-8: a confidence edit leaves the recency order unchanged ...
    let slot1 = g.types.id("slot/1");
    g.set_edge(holder, slot1, vs[1].0, 0.75).unwrap();
    assert_eq!(
        walk.scores(&g, holder).unwrap(),
        [(vs[1].1, 1.), (vs[0].1, 0.25)]
    );
    // ... and a revision edit reorders it, with every weight unchanged
    g.set_attr(vs[0].0, revision, qlm_alu::Value::int(5))
        .unwrap();
    assert_eq!(
        walk.scores(&g, holder).unwrap(),
        [(vs[0].1, 1.), (vs[1].1, 0.25)]
    );
}

#[test]
fn a_reached_node_without_an_exact_clock_is_refused() {
    let (mut g, holder, vs) = versioned(&[(0, 1), (1, 2)]);
    let (revision, value_of) = (g.types.id("revision"), g.types.id("value_of"));
    let through = [value_of];
    let starts = [holder];
    let walk = |clock| Walk {
        starts: &starts,
        exclude: &[],
        second: None,
        combine: Combine::Max,
        relations: Relations::Numbered("slot/"),
        through: Some(Relations::Only(&through)),
        scoring: EdgeScore::Recency {
            decay: decay::Decay::PerStep(0.5),
            clock,
        },
    };
    let missing = g.types.id("no-such-clock");
    let refused = |g: &Graph, clock| {
        matches!(
            walk(clock).scores(g, holder),
            Err(StateError::Malformed("walk clock"))
        )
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
    let through = [value_of];
    let walk = Walk {
        starts: &[holder],
        exclude: &[],
        second: None,
        combine: Combine::Max,
        relations: Relations::Numbered("slot/"),
        through: Some(Relations::Only(&through)),
        scoring: EdgeScore::Weight,
    };
    assert_eq!(
        walk.scores(&g, holder).unwrap(),
        [(vs[0].1, 0.125), (extra, 0.125)]
    );
    // a version with no value edge contributes nothing (a retired version keeps its node, not its value)
    g.remove_edges(vs[0].0, value_of).unwrap();
    assert!(walk.scores(&g, holder).unwrap().is_empty());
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
    assert_eq!(two.address(&mut g, at), two.scores(&g, at));
    let rel = g.types.id(sequence::PRECEDES);
    g.remove_edges(0, rel).unwrap();
    assert!(matches!(two.scores(&g, at), Err(StateError::Malformed(_))));
}

#[test]
fn ordered_destinations_reduce_all_paths_or_refuse_the_whole_projection() {
    for combine in [Combine::Max, Combine::Sum] {
        let scores = combine
            .destinations(4096, |send| {
                send(4095, -1.)?;
                send(64, -2.)?;
                send(64, -1.)?;
                send(63, -1.)
            })
            .unwrap();
        assert_eq!(scores.keys().copied().collect::<Vec<_>>(), [63, 64, 4095]);
        assert_eq!(
            scores[&64],
            match combine {
                Combine::Max => -1.,
                Combine::Sum => -3.,
            }
        );
        assert_eq!(combine.destinations(0, |_| Ok(())).unwrap().len(), 0);
        assert_eq!(
            combine.destinations(2, |send| {
                send(0, 1.)?;
                send(2, 1.)
            }),
            Err(StateError::Malformed("unknown walk target"))
        );
        assert_eq!(
            combine.destinations(2, |send| {
                send(0, 1.)?;
                send(1, f64::NAN)
            }),
            Err(StateError::Weight)
        );
        assert_eq!(
            combine.destinations(2, |send| {
                send(1, 1.)?;
                Err(StateError::Budget("walk paths"))
            }),
            Err(StateError::Budget("walk paths"))
        );
    }
    assert_eq!(
        Combine::Sum.destinations(1, |send| {
            send(0, f64::MAX)?;
            send(0, f64::MAX)
        }),
        Err(StateError::Weight)
    );
}

#[test]
fn successor_places_use_occurrence_order_even_for_ties() {
    let mut g = fixture();
    let rel = g.types.id(sequence::PRECEDES);
    for n in 0..6 {
        g.remove_edges(n, rel).unwrap();
    }
    let order = [0, 5, 1, 4, 3, 2, 6];
    for pair in order.windows(2) {
        g.add_edge(pair[0], rel, pair[1], 1.).unwrap();
    }
    let t = g.types.get("row").unwrap();
    let absent = g.declare_dense("missing", 2).unwrap();
    let path = g.occurrences(occurrence::FORM, 3, 7).unwrap();
    let policy = Bilinear {
        query: Query::Vector(&[0., 0.]),
        keys: Keys::Dense(t),
        candidates: Candidates::Successors {
            except: 0,
            modes: &[Mode::Observed],
        },
        bias: Bias::None,
        kernel: Kernel::Dot,
    };
    assert_eq!(policy.successor_places(&path).unwrap(), [(1, 0.), (5, 0.)]);
    assert_eq!(policy.scores(&g, 6).unwrap(), [(2, 0.), (5, 0.)]);
    assert_eq!(policy.scores(&g, 1).unwrap(), [(5, 0.)]);
    let empty = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    let no_tokens = empty.occurrences(occurrence::FORM, 3, 7).unwrap();
    assert_eq!(
        policy.successor_places(&no_tokens),
        Err(StateError::Malformed("expected Token query"))
    );
    let no_key = Bilinear {
        keys: Keys::Dense(absent),
        ..policy
    };
    assert_eq!(
        no_key.successor_places(&path),
        Err(StateError::Malformed("missing key"))
    );
    assert_eq!(
        no_key.scores(&g, 6),
        Err(StateError::Malformed("missing key"))
    );
    let invalid = Bilinear {
        bias: Bias::Distance(&[f64::NAN]),
        keys: Keys::Dense(t),
        ..no_key
    };
    assert_eq!(invalid.successor_places(&path), Err(StateError::Weight));
    assert_eq!(invalid.scores(&g, 6), Err(StateError::Weight));
    let other = Bilinear {
        candidates: Candidates::Dense {
            kind: t,
            causal: false,
        },
        ..invalid
    };
    assert!(matches!(
        other.successor_places(&path),
        Err(StateError::Malformed(_))
    ));
}

#[test]
fn successor_places_preserve_all_seven_token_orders() {
    let mut cases = 0;
    for number in 0..5040 {
        let mut code = number;
        let mut order = [0, 1, 2, 3, 4, 5, 6];
        for i in (1..7).rev() {
            order.swap(i, code % (i + 1));
            code /= i + 1;
        }
        let mut g = fixture();
        let rel = g.types.id(sequence::PRECEDES);
        for n in 0..6 {
            g.remove_edges(n, rel).unwrap();
        }
        for p in order.windows(2) {
            g.add_edge(p[0], rel, p[1], 1.).unwrap();
        }
        let t = g.types.get("row").unwrap();
        let path = g.occurrences(occurrence::FORM, 3, 7).unwrap();
        let values = [1, 2, 0, 2, 0, 1, 2];
        for tied in [false, true] {
            for both in [false, true] {
                let modes: &[Mode] = if both {
                    &[Mode::Observed, Mode::Statistical]
                } else {
                    &[Mode::Observed]
                };
                let b = Bilinear {
                    query: if tied {
                        Query::Vector(&[0., 0.])
                    } else {
                        Query::Dense(t)
                    },
                    keys: Keys::Dense(t),
                    candidates: Candidates::Successors { except: 0, modes },
                    bias: Bias::None,
                    kernel: if tied {
                        Kernel::Dot
                    } else {
                        Kernel::NegSquaredDistance
                    },
                };
                let expected: Vec<_> = (1..6)
                    .filter(|i| values[order[i + 1]] != 0 && (both || order[i + 1] != 3))
                    .map(|i| {
                        (
                            i,
                            if tied {
                                0.0f64
                            } else {
                                -((order[6] as f64 - order[i] as f64).powi(2))
                            },
                        )
                    })
                    .collect();
                let actual = b.successor_places(&path).unwrap();
                assert_eq!(actual.len(), expected.len());
                for ((a, x), (e, y)) in actual.iter().zip(&expected) {
                    assert_eq!((*a, x.to_bits()), (*e, y.to_bits()));
                }
                let mut by_id: Vec<_> = expected.iter().map(|&(p, x)| (order[p], x)).collect();
                by_id.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                assert_eq!(b.scores(&g, order[6]).unwrap(), by_id);
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 20160);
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
        combine: Combine::Sum,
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
    assert_eq!(scores, vec![(2, 0.5)]);
    assert_eq!(support.len(), paths.len());
    assert!(!std::ptr::eq(paths[0].first.edge, paths[1].first.edge));
    let originals: Vec<_> = g.relation_edges(0, r).collect();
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
        combine: Combine::Max,
        relations: Relations::Only(&[r]),
        through: None,
        scoring: EdgeScore::Recency {
            decay: decay::Decay::PerStep(0.5),
            clock,
        },
    };
    assert!(matches!(
        walk.visit_paths(&g, |_| Err(StateError::Budget("stop"))),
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
        combine: Combine::Sum,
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
    assert_eq!(before.0, [(1, 4.)]);
    g.set_edge(0, b, 2, 1.).unwrap();
    let changed = read(&g);
    assert_eq!(changed.0, [(1, 2.), (2, 2.)]);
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
