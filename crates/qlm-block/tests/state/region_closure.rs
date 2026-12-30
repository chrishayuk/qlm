//! Closing a region, over every small graph: a kept one is exactly what was written, a discarded one leaves nothing.
use qlm_alu::{NodeId as Reference, Value};
use qlm_block::state::{Graph, Mode, NodeKind, Provenance, StateBudgets};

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
fn every_three_node_region_is_kept_exactly_or_leaves_nothing() {
    for edges in 0usize..512 {
        let mut g = Graph::new();
        g.set_state_budgets(budgets(4));
        let link = g.types.id("link");
        let field = g.types.id("source");
        let key = g.types.id("member");
        let row = g.declare_dense("sample", 2).unwrap();
        let outer = add(&mut g);
        let member = Value::int(2);
        g.set_attr(outer, key, member.clone()).unwrap();
        g.set_dense(outer, row, &[1., 2.]).unwrap();
        let start = g.clone();
        let region = g.open_region(budgets(3)).unwrap();
        let ids = [add(&mut g), add(&mut g), add(&mut g)];
        // Owners are written in reverse order, so the order of arrival is not the order of ids.
        for (i, &n) in ids.iter().enumerate().rev() {
            g.set_attr(n, key, member.clone()).unwrap();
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
        let written = g.clone();
        let mut kept = g.clone();
        kept.keep_region(&region).unwrap();
        assert_eq!(kept.first_difference(&written, &|_| false), None);
        assert_eq!(kept.with_attr(key, &member), [outer, 1, 2, 3]);
        assert_eq!(kept.dense_nodes(row), [outer, 1, 2, 3]);
        assert_eq!(kept.incoming(outer, link), [3, 2, 1]);
        for (j, &n) in ids.iter().enumerate().skip(1) {
            let sources: Vec<_> = (0..3)
                .rev()
                .filter(|i| edges & (1 << (3 * i + j)) != 0)
                .map(|i| ids[i])
                .collect();
            assert_eq!(kept.incoming(n, link), sources);
        }
        g.discard_region(&region).unwrap();
        assert_eq!(g.first_difference(&start, &|_| false), None);
        assert_eq!(g.with_attr(key, &member), [outer]);
        assert_eq!((g.dense_nodes(row), g.dense_values()), (vec![outer], 2));
        assert!(g.incoming(outer, link).is_empty());
        // The ids are free again, and nothing of their old nodes comes back.
        let n = add(&mut g);
        assert_eq!(n, ids[0]);
        assert!(g.attr(n, key).is_none() && g.dense(n, row).is_none());
        assert!(g.incoming(n, link).is_empty() && g.outgoing(n).as_slice().is_empty());
    }
}
