//! Use a small Boolean reachability oracle independent of traversal and remapping.
use qlm_alu::{NodeId as Reference, Value};
use qlm_wgraph::{Graph, LiftTable, Mode, NodeKind, Predict, Provenance, StateBudgets, StateError};

fn budgets(max_nodes: usize) -> StateBudgets {
    StateBudgets {
        max_nodes,
        max_edges: 4,
        max_dense_values: 8,
    }
}
fn add(g: &mut Graph) -> usize {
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

#[test]
fn every_three_node_closure_keeps_distinct_owners_and_rebuilds_incidence() {
    for edges in 0usize..512 {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(budgets(4));
        let link = g.types.id("link");
        let field = g.types.id("source");
        let row = g.declare_dense("sample", 2).unwrap();
        let outer = add(&mut g);
        let key = g.types.id("member");
        g.set_features(outer, key, &[(1, 1.)]).unwrap();
        let mut lift = LiftTable::default();
        lift.map.insert((1, 2), 2.);
        g.budgets.max_addr = 4;
        let region = g.open_region(budgets(3)).unwrap();
        let ids = [add(&mut g), add(&mut g), add(&mut g)];
        // Insert owners in reverse order. Commit rebuilds incident rows in
        // source-slot order, while dense rows retain their write order.
        for (i, &n) in ids.iter().enumerate().rev() {
            g.set_features(n, key, &[(2, 1.)]).unwrap();
            g.set_dense(n, row, &[-0., i as f64]).unwrap();
            for (j, &target) in ids.iter().enumerate() {
                if edges & (1 << (3 * i + j)) == 0 {
                    continue;
                }
                if j == 0 {
                    g.set_attr(n, field, Value::Ref(Reference::from_index(target)))
                        .unwrap();
                } else {
                    g.add_edge(n, link, target, 0.25).unwrap();
                }
            }
            g.add_edge(n, link, outer, 1.).unwrap();
        }
        for roots in 0usize..8 {
            let mut kept = roots;
            for _ in 0..3 {
                for i in 0..3 {
                    if kept & (1 << i) != 0 {
                        kept |= (edges >> (3 * i)) & 7;
                    }
                }
            }
            let mut edit = g.clone();
            let starts: Vec<_> = ids
                .iter()
                .enumerate()
                .rev()
                .filter(|(i, _)| roots & (1 << i) != 0)
                .flat_map(|(_, n)| [*n, *n])
                .collect();
            let mut bad = starts.clone();
            bad.push(outer);
            assert!(matches!(
                edit.commit_region(&region, &bad),
                Err(StateError::Malformed(_))
            ));
            assert_eq!(edit.open_regions(), 1);
            let m = edit.commit_region(&region, &starts).unwrap();
            let count = kept.count_ones() as usize;
            assert_eq!((m.kept(), m.released()), (count, 3 - count));
            assert_eq!(m.get(outer), Some(outer));
            assert_eq!(m.get(4), None);
            let dest = |i: usize| {
                (kept & (1 << i) != 0).then(|| 1 + (kept & ((1 << i) - 1)).count_ones() as usize)
            };
            // A stale posting may still point to a valid, reassigned owner.
            assert_eq!(
                edit.address_typed(outer, key, key, &lift),
                (1..=count).map(|n| (n, 1.)).collect::<Vec<_>>()
            );
            assert_eq!(edit.dense_nodes(row), (1..=count).collect::<Vec<_>>());
            let layout = edit.dense_rows(row).unwrap();
            assert_eq!(
                (0..layout.len())
                    .map(|i| layout.owner(i).unwrap())
                    .collect::<Vec<_>>(),
                (0..3).rev().filter_map(dest).collect::<Vec<_>>()
            );
            assert_eq!(edit.incoming(outer, link), (1..=count).collect::<Vec<_>>());
            for (i, &old) in ids.iter().enumerate() {
                assert_eq!(m.get(old), dest(i));
                let Some(n) = dest(i) else {
                    continue;
                };
                assert_eq!(
                    edit.dense(n, row)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    [(-0.0f64).to_bits(), (i as f64).to_bits()]
                );
                let expected = (edges & (1 << (3 * i)) != 0)
                    .then(|| Value::Ref(Reference::from_index(dest(0).unwrap())));
                assert_eq!(edit.attr(n, field), expected.as_ref());
                let sources = (0..3)
                    .filter(|s| i != 0 && edges & (1 << (3 * s + i)) != 0)
                    .filter_map(dest)
                    .collect::<Vec<_>>();
                assert_eq!(edit.incoming(n, link), sources);
            }
        }
    }
}
