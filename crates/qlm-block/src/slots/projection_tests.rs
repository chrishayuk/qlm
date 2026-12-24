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
    let rates = tables.rates().unwrap();
    let predict = |weights: &[(u32, f64)]| {
        let base = [-std::f64::consts::LN_2; 2];
        let p = tables
            .proposal(&base, weights, &[0, 0], &vec![], None, rates.at(None))
            .unwrap();
        ReadTables::SELECTION
            .apply(&base, p.as_ref())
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
        .assignment_offers(&scope, &cfg, Some(3), &mut |_, _| Ok(()), |_, row, pins| {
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
        .assignment_offers(
            &overlapping,
            &cfg,
            Some(3),
            &mut |_, _| Ok(()),
            |a, _, pins| {
                witnesses.push((a.starts[0], pins.0.into_iter().collect::<Vec<_>>()));
            },
        )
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
            .assignment_offers(&scope, &cfg, word, &mut |_, _| Ok(()), |_, _, _| {
                panic!("no eligible demand")
            })
            .unwrap();
        assert_eq!(control[0][0].weight.to_bits(), rows[0][0].weight.to_bits());
    }
    // An earlier validation cannot mask a broken link on a subsequent read.
    let value = g.types.get(versions::names::VALUE_OF).unwrap();
    g.remove_edges(versions[3], value).unwrap();
    assert!(SlotView::of(&g)
        .assignment_offers(
            &overlapping,
            &cfg,
            Some(3),
            &mut |_, _| Ok(()),
            |_, _, _| panic!("malformed first walk")
        )
        .is_err());
    g.add_edge(versions[3], value, 3, 1.).unwrap();
    let mut restored = vec![];
    SlotView::of(&g)
        .assignment_offers(
            &overlapping,
            &cfg,
            Some(3),
            &mut |_, _| Ok(()),
            |a, _, pins| {
                restored.push((a.starts[0], pins.0.into_iter().collect::<Vec<_>>()));
            },
        )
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
            .assignment_offers(&scope, &cfg, Some(3), &mut |_, _| Ok(()), |a, _, p| {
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

#[test]
fn compiled_primary_rates_match_the_original_slot_estimator_for_every_support() {
    let mut t = ReadTables {
        context: 2,
        a: 0.1,
        b: 4.,
        n_classes: 1,
        ..Default::default()
    };
    // All eight combinations of total, hits and fitted weight, including
    // fitted-only and hits-only addresses. Neither column is the key set.
    for i in 0..80 {
        let k = vec![-1, i];
        if i & 1 != 0 {
            t.n.insert(k.clone(), i as f64 + 0.125);
        }
        if i & 2 != 0 {
            t.hit.insert(k.clone(), 0.25);
        }
        if i & 4 != 0 {
            t.lam.insert(k, [-0., 0., 0.1, 1.][i as usize % 4]);
        }
    }
    t.check().unwrap();
    let rates = t.rates().unwrap();
    assert_eq!(rates.bytes(), 70 * std::mem::size_of::<([i64; 2], f64)>());
    for i in -1..=80 {
        let k = vec![-1, i];
        let n = t.n.get(&k).copied().unwrap_or_default();
        let h = t.hit.get(&k).copied().unwrap_or_default();
        let expected = t
            .lam
            .get(&k)
            .copied()
            .unwrap_or((h + t.a) / (n + t.a + t.b));
        assert_eq!(rates.at(Some(&k)).to_bits(), expected.to_bits());
        assert_eq!(t.lam(&k).to_bits(), expected.to_bits());
    }

    let key = vec![-1, 7];
    assert_eq!(rates.at(Some(&key)), 1.);
    t.lam.insert(key.clone(), 0.);
    assert_eq!(t.rates().unwrap().at(Some(&key)), 0.);
    assert_eq!(rates.at(Some(&key)), 1.);
}

#[test]
fn compiled_gate_scales_only_supported_slot_offers() {
    let key = vec![-1, 3];
    let t = ReadTables {
        context: 2,
        a: 0.1,
        b: 4.,
        n_classes: 3,
        gate: super::Columns {
            lam: [(key.clone(), 0.9)].into(),
            ..Default::default()
        },
        classes: [((key.clone(), None), [(1, 2.)].into())].into(),
        ..Default::default()
    };
    let rates = t.rates().unwrap();
    let lp = vec![0.25_f64.ln(); 4];
    let mix = |weights: &[(u32, f64)]| {
        let p = t
            .proposal(
                &lp,
                weights,
                &[0, 1, 2, 0],
                &key,
                None,
                rates.at(Some(&key)),
            )
            .unwrap();
        ReadTables::SELECTION.apply(&lp, p.as_ref()).unwrap()
    };
    let out = mix(&[(1, 1.)]);
    assert!((out[1].exp() - (0.1 * 0.25 + 0.9)).abs() < 1e-12);
    assert!((out.iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-12);
    assert_eq!(mix(&[]), lp);
    assert_eq!(mix(&[(8, 1.)]), lp);
}

#[test]
fn dependency_slot() {
    use crate::dependency_panel::{bits, probe, Rows};
    let k = vec![-1, 3];
    let t = ReadTables {
        context: 2,
        a: 0.1,
        b: 4.,
        n_classes: 3,
        gate: super::Columns {
            n: [(k.clone(), 10.)].into(),
            hit: [(k.clone(), 5.)].into(),
            ..Default::default()
        },
        classes: [((k.clone(), None), [(1, 2.), (2, 3.)].into())].into(),
        post: [(k.clone(), [(3, 2.)].into())].into(),
        post_k: 2.,
        ..Default::default()
    };
    let run = |t: &ReadTables| -> Result<Rows, String> {
        t.check()?;
        let rate = t.rates()?.at(Some(&k));
        let lp = vec![0.25_f64.ln(); 4];
        let p = t
            .proposal(&lp, &[(1, 1.), (2, 1.)], &[0, 1, 2, 0], &k, None, rate)
            .unwrap();
        let row = ReadTables::SELECTION.apply(&lp, p.as_ref()).unwrap();
        Ok((vec![rate.to_bits()], bits(&t.post(&row, &k).unwrap())))
    };
    for field in ["a", "b", "n", "hit", "post_k"] {
        probe(
            "B1.2",
            field,
            &t,
            [0., 1.25, 6.],
            |x, v| match field {
                "a" => x.a = v,
                "b" => x.b = v,
                "n" => *x.n.get_mut(&k).unwrap() = v,
                "hit" => *x.hit.get_mut(&k).unwrap() = v,
                _ => x.post_k = v,
            },
            run,
        );
    }
    let mut fitted = t.clone();
    fitted.lam.insert(k.clone(), 0.8);
    let e = probe(
        "B1.2",
        "fitted",
        &fitted,
        [None, Some(0.82), Some(0.)],
        |x, v| {
            x.lam.clear();
            if let Some(w) = v {
                x.lam.insert(k.clone(), w);
            }
        },
        run,
    );
    assert_eq!(e[2], "both");
    assert_eq!(
        probe(
            "B1.2",
            "masked_hits",
            &fitted,
            [0., 5.1, 9.],
            |x, v| *x.hit.get_mut(&k).unwrap() = v,
            run
        ),
        ["same"; 3]
    );

    // An explicit override, including zero, must mask the counts only
    // until it is removed. Rebuilding the same table restores both rows.
    for weight in [0., 0.8] {
        let mut with_override = t.clone();
        with_override.lam.insert(k.clone(), weight);
        let fixed = run(&with_override).unwrap();
        for hits in [0., 5.1, 9.] {
            let mut altered = with_override.clone();
            *altered.hit.get_mut(&k).unwrap() = hits;
            assert_eq!(fixed, run(&altered).unwrap());
            altered.lam.remove(&k);
            let (rate, row) = run(&altered).unwrap();
            let actual = f64::from_bits(rate[0]);
            assert_eq!(
                actual.to_bits(),
                ((hits + t.a) / (10. + t.a + t.b)).to_bits()
            );
            assert_ne!(row, run(&t).unwrap().1);
            altered.lam.insert(k.clone(), weight);
            assert_eq!(fixed, run(&altered).unwrap());
        }
    }
}
