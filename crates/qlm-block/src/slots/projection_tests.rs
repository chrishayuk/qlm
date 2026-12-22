use super::{
    marginal, project,
    support::{Assignment, ReadScope},
    Offer, ReadTables,
};

#[test]
fn equal_words_use_the_strongest_marginal_independent_of_node_order() {
    // The two interpretations offer distinct referents of word 0. Word 1
    // competes in both so losing mass changes the normalized prediction.
    let scope = ReadScope {
        assignments: [(3, 0.25), (4, 0.75)]
            .map(|(node, p)| Assignment {
                p,
                starts: vec![node],
                via: vec![(2, node, p)],
            })
            .into(),
        exclude: vec![],
    };
    let tables = ReadTables {
        a: 1.,
        b: 1.,
        n_classes: 1,
        ..Default::default()
    };
    let predict = |weights: &[(u32, f64)]| {
        tables
            .mix(
                &[-std::f64::consts::LN_2; 2],
                weights,
                &[0, 0],
                &vec![],
                None,
            )
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let run = |weak, strong| {
        let offers = marginal(
            &scope,
            [weak, strong]
                .map(|node| {
                    vec![
                        Offer {
                            node,
                            word: 0,
                            weight: 1.,
                        },
                        Offer {
                            node: 9,
                            word: 1,
                            weight: 0.5,
                        },
                    ]
                })
                .into(),
        );
        assert_eq!(offers.len(), 3);
        for (node, w) in [(weak, 0.25), (strong, 0.75), (9, 0.5)] {
            assert_eq!(offers.iter().find(|o| o.node == node).unwrap().weight, w);
        }
        predict(&project(offers))
    };
    let expected = predict(&[(0, 0.75), (1, 0.5)]);
    assert_ne!(expected, predict(&[(0, 0.25), (1, 0.5)]));
    assert_ne!(expected, predict(&[(0, 1.), (1, 0.5)]));
    assert_eq!(run(11, 10), expected);
    assert_eq!(run(10, 11), expected);
}

#[test]
fn ranked_and_distinct_offers_preserve_their_bits() {
    let offers = [(5, 2, 0.625), (6, 1, 0.5), (7, 2, 0.25)].map(|(node, word, weight)| Offer {
        node,
        word,
        weight,
    });
    assert_eq!(project(offers.to_vec()), vec![(1, 0.5), (2, 0.625)]);
    assert_eq!(project(offers[..2].to_vec()), vec![(1, 0.5), (2, 0.625)]);
    assert!(project(vec![]).is_empty());
}

#[test]
fn settlement_pins_losing_and_tied_paths_but_never_an_excluded_destination() {
    use super::{commit_binding, versions, Binding, SlotConfig, SlotView};
    use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 16,
        max_edges: 12,
        max_dense_values: 0,
    });
    versions::declare_relations(&mut g, &[versions::Declared::SlotClasses(4)]);
    let label = g.types.id(crate::cycle::ENTITY_WORD);
    for word in [0, 1, 2, 3, 3] {
        let n = g
            .add_node(
                NodeKind::Entity,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "fixture".into(),
                },
            )
            .unwrap();
        g.set_attr(n, label, qlm_alu::Value::int(word)).unwrap();
    }
    // Node 3 has a direct witness and two weaker paths via excluded
    // intermediates. Node 4 has the same word, but is excluded.
    let mut versions = Vec::new();
    for (source, class, target) in [
        (0, 0, 1),
        (0, 1, 2),
        (0, 2, 3),
        (1, 0, 3),
        (2, 0, 3),
        (0, 3, 4),
    ] {
        commit_binding(
            &mut g,
            Binding {
                source,
                class,
                target,
                revision: 1,
            },
            2,
        )
        .unwrap();
        versions.push(g.edges(source, g.types.get(&format!("slot/{class}")).unwrap())[0].dst);
    }
    let cfg = SlotConfig {
        slot_of: vec![0, 1, 2, 3],
        value: vec![true; 4],
        addressable: vec![true; 4],
        recency: 0.,
        rho: 0.25,
        carry: false,
        consume: false,
    };
    let scope = ReadScope {
        assignments: vec![Assignment {
            p: 1.,
            starts: vec![0],
            via: vec![],
        }],
        exclude: vec![1, 2, 4],
    };
    let view = SlotView::of(&g);
    let mut recorded = vec![];
    let rows = view
        .assignment_offers(&scope, &cfg, Some(3), |_, row, pins| {
            assert_eq!(row.len(), 1);
            recorded.extend(pins.0);
        })
        .unwrap();
    assert_eq!(recorded, versions[..5]);

    // A repeated interpretation still has its own direct and two-hop
    // support. Changing which node starts the walk changes its pins.
    let overlapping = ReadScope {
        assignments: [0, 1, 0]
            .map(|start| Assignment {
                p: 1. / 3.,
                starts: vec![start],
                via: vec![],
            })
            .into(),
        exclude: vec![1, 2, 4],
    };
    let mut witnesses = vec![];
    let per = view
        .assignment_offers(&overlapping, &cfg, Some(3), |a, _, pins| {
            witnesses.push((a.starts[0], pins.0.into_iter().collect::<Vec<_>>()));
        })
        .unwrap();
    assert_eq!(
        witnesses,
        vec![
            (0, versions[..5].to_vec()),
            (1, vec![versions[3]]),
            (0, versions[..5].to_vec()),
        ]
    );
    assert_eq!(per.len(), 3);
    for row in per {
        assert_eq!(row.len(), 1);
        assert_eq!((row[0].node, row[0].weight), (3, 1.));
    }
    assert_eq!(rows[0].len(), 1);
    assert_eq!((rows[0][0].node, rows[0][0].weight), (3, 1.));
    for word in [None, Some(1)] {
        let control = view
            .assignment_offers(&scope, &cfg, word, |_, _, _| panic!("no eligible demand"))
            .unwrap();
        assert_eq!(control[0][0].weight.to_bits(), rows[0][0].weight.to_bits());
    }
    // An earlier validation cannot mask a broken link on a subsequent read.
    let value = g.types.get(versions::names::VALUE_OF).unwrap();
    g.remove_edges(versions[3], value).unwrap();
    assert!(SlotView::of(&g)
        .assignment_offers(&overlapping, &cfg, Some(3), |_, _, _| panic!(
            "malformed first walk"
        ))
        .is_err());
    g.add_edge(versions[3], value, 3, 1.).unwrap();
    let mut restored = vec![];
    SlotView::of(&g)
        .assignment_offers(&overlapping, &cfg, Some(3), |a, _, pins| {
            restored.push((a.starts[0], pins.0.into_iter().collect::<Vec<_>>()));
        })
        .unwrap();
    assert_eq!(restored, witnesses);

    // One expired dependency invalidates only the version on the path
    // through 1. Start at 0 first (indirect) or 1 first (direct). The
    // surviving paths through 2 and directly to 3 must still be offered.
    use crate::cycle::selection::names::{DERIVED_FROM, EXPIRED};
    let dead = g
        .add_node(
            NodeKind::Result,
            Provenance {
                mode: Mode::Supplied,
                by: None,
                op: "fixture".into(),
            },
        )
        .unwrap();
    let expired = g.types.id(EXPIRED);
    let from = g.types.id(DERIVED_FROM);
    g.set_attr(dead, expired, qlm_alu::Value::Bool(true))
        .unwrap();
    g.add_edge(versions[3], from, dead, 1.).unwrap();
    for starts in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
        let scope = ReadScope {
            assignments: starts
                .map(|n| Assignment {
                    p: 1. / 3.,
                    starts: vec![n],
                    via: vec![],
                })
                .into(),
            exclude: vec![1, 2, 4],
        };
        let mut pins = std::collections::BTreeMap::new();
        let rows = SlotView::of(&g)
            .assignment_offers(&scope, &cfg, Some(3), |a, _, p| {
                pins.insert(a.starts[0], p.0.into_iter().collect::<Vec<_>>());
            })
            .unwrap();
        for (n, row) in starts.into_iter().zip(rows) {
            if n == 1 {
                assert!(row.is_empty());
                assert!(!pins.contains_key(&n));
            } else {
                assert_eq!(row.len(), 1);
                assert_eq!((row[0].node, row[0].weight.to_bits()), (3, 1f64.to_bits()));
            }
        }
        assert_eq!(pins[&0], [versions[1], versions[2], versions[4]]);
        assert_eq!(pins[&2], [versions[4]]);
    }
}
