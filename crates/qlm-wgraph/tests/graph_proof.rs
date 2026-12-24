use qlm_wgraph::policies::{Combine, EdgeScore, NumberedRows, Relations, Walk};
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};
struct OwnCheck;
#[test]
fn custom_markers_cannot_invent_a_walk_destination() {
    for actual in [None, Some(2), Some(3)] {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 8,
            max_edges: 8,
            max_dense_values: 0,
        });
        for _ in 0..4 {
            g.add_node(
                NodeKind::Event,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "probe".into(),
                },
            )
            .unwrap();
        }
        let slot = g.types.id("slot/1");
        let link = g.types.id("value_of");
        g.add_edge(0, slot, 1, 1.).unwrap();
        if let Some(target) = actual {
            g.add_edge(1, link, target, 1.).unwrap();
        }
        g.remember_checked(
            OwnCheck,
            &[(1, Some(link))].into(),
            &[0].into(),
            &["value_of"],
            "version_of",
            &Default::default(),
        );
        let mut rows = NumberedRows::new(&g, "slot/");
        rows.prepare(0, |_, _| Ok::<_, ()>(())).unwrap();
        let old = rows.functional(&g, 1, link).unwrap().map(|e| e.dst);
        let marker = rows.checked_link(OwnCheck, 1, Some(link));
        let next = rows.functional(&g, 1, link).unwrap().map(|e| e.dst);
        let walk = Walk {
            starts: &[0],
            exclude: &[],
            second: None,
            combine: Combine::Max,
            relations: Relations::Prepared(&rows, &Default::default()),
            through: Some(Relations::Only(&[link])),
            scoring: EdgeScore::Weight,
        };
        let direct = walk
            .scores_with(&g, Vec::new(), |out, p| {
                out.push(p.destination());
                Ok(())
            })
            .unwrap();
        let projected = rows
            .scores_with(&walk, Vec::new(), |out, p| {
                out.push(p.destination());
                Ok(())
            })
            .unwrap();
        assert_eq!(marker, Some(actual));
        assert_eq!(direct, projected);
        assert_eq!(old, next);
    }
}
#[test]
fn retain_real_witnesses_across_compaction_mutation_and_fork() {
    use qlm_wgraph::basics::TypeId;
    for action in 0..8 {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 8,
            max_edges: 8,
            max_dense_values: 0,
        });
        for _ in 0..5 {
            g.add_node(
                NodeKind::Event,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "probe".into(),
                },
            )
            .unwrap();
        }
        let slot = g.types.id("slot/1");
        let link: TypeId = g.types.id("value_of");
        let earlier = g.types.id("other0");
        let later = g.types.id("other1");
        g.add_edge(0, slot, 1, 1.).unwrap();
        g.add_edge(1, earlier, 4, 0.5).unwrap();
        g.add_edge(1, link, 2, -0.).unwrap();
        g.add_edge(1, later, 3, 1.).unwrap();

        g.remember_checked(
            OwnCheck,
            &[(1, Some(link))].into(),
            &[0].into(),
            &["value_of"],
            "version_of",
            &Default::default(),
        );
        let base = g.clone();
        match action {
            0 => {}
            1 => {
                g.remove_edges(1, earlier).unwrap();
            }
            2 => {
                g.remove_edges(1, later).unwrap();
                g.remove_edges(1, earlier).unwrap();
            }
            3 => {
                g.set_edge(1, earlier, 4, 0.3).unwrap();
            }
            4 => {
                g.remove_edges(1, link).unwrap();
            }
            5 => {
                g.set_edge(1, link, 3, 0.9).unwrap();
            }
            6 => {
                g.add_edge(1, link, 2, 0.1).unwrap();
            }
            _ => {
                let next = g.types.id("version_of");
                g.add_edge(4, next, 0, 1.).unwrap();
            }
        }
        for graph in [&base, &g] {
            let mut rows = NumberedRows::new(graph, "slot/");
            rows.prepare(0, |_, _| Ok::<_, ()>(())).unwrap();
            let marked = rows.checked_link(OwnCheck, 1, Some(link));
            let walk = Walk {
                starts: &[0],
                exclude: &[],
                second: None,
                combine: Combine::Max,
                relations: Relations::Prepared(&rows, &Default::default()),
                through: Some(Relations::Only(&[link])),
                scoring: EdgeScore::Weight,
            };
            let observe = |out: &mut Vec<_>, path: qlm_wgraph::policies::WalkPath<'_>| {
                let edge = path.first.through.unwrap();
                let original = graph.relation_edges(1, link).any(|e| std::ptr::eq(edge, e));
                out.push((path.destination(), edge.weight.to_bits(), original));
                Ok(())
            };
            let direct = walk.scores_with(graph, Vec::new(), observe).unwrap();
            let projected = rows.scores_with(&walk, Vec::new(), observe).unwrap();
            if std::ptr::eq(graph, &base) || action == 0 {
                assert_eq!(marked, Some(Some(2)));
            } else {
                assert_eq!(marked, None);
            }
            assert_eq!(direct, projected);
        }
    }
}
