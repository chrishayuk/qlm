//! Supplied identity and updates only. No lexical rule chooses a referent.
use qlm_block::slots::{commit_binding, Binding, SlotView};
use qlm_block::SlotConfig;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};
fn fixture(max_edges: usize) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 5,
        max_edges,
        max_dense_values: 0,
    });
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    for w in [1, 1, 2, 2, 3] {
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
        g.set_attr(n, label, qlm_alu::Value::int(w)).unwrap();
    }
    g
}
fn cfg() -> SlotConfig {
    SlotConfig {
        slot_of: vec![0; 8],
        value: vec![true; 8],
        addressable: vec![true; 8],
        recency: 0.5,
        rho: 0.,
        carry: false,
        consume: false,
    }
}
fn fact(source: usize, target: usize, revision: u64) -> Binding {
    Binding {
        source,
        class: 0,
        target,
        revision,
    }
}
#[test]
fn identities_versions_and_current_inverse_are_independent_of_labels() {
    let mut g = fixture(4);
    for b in [fact(0, 2, 1), fact(1, 3, 1), fact(0, 3, 3), fact(0, 2, 5)] {
        commit_binding(&mut g, b, 3).unwrap();
    }
    let rel = g.types.get("slot/0").unwrap();
    assert_eq!(g.incoming(2, rel), [0]);
    assert_eq!(g.incoming(3, rel), [1]);
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    g.set_attr(0, label, qlm_alu::Value::int(6)).unwrap();
    let view = SlotView::of(&g);
    assert_eq!(view.binding_at(0, 0, 0).unwrap(), None);
    for (at, expected) in [
        (1, fact(0, 2, 1)),
        (2, fact(0, 2, 1)),
        (4, fact(0, 3, 3)),
        (5, fact(0, 2, 5)),
    ] {
        assert_eq!(view.binding_at(0, 0, at).unwrap(), Some(expected));
    }
    assert_eq!(view.binding_at(1, 0, 5).unwrap(), Some(fact(1, 3, 1)));
    assert_eq!(
        view.paths_from(0, &cfg(), &[], 1).unwrap()[0].destination(),
        2
    );
    assert_eq!(
        view.paths_from(1, &cfg(), &[], 1).unwrap()[0].destination(),
        3
    );
    assert!(view.transition(6, &[3], &cfg(), 6).is_err());
}
#[test]
fn refused_update_keeps_current_and_prior_occurrences() {
    let mut g = fixture(2);
    commit_binding(&mut g, fact(0, 2, 1), 2).unwrap();
    for rev in [0, 1, 1 << 53, u64::MAX] {
        assert!(commit_binding(&mut g, fact(0, 4, rev), 2).is_err())
    }
    // an explicit binding keeps its hard bound: only the span policy retires, and only an unpinned occurrence
    assert!(commit_binding(&mut g, fact(0, 4, 2), 1).is_err());
    assert!(commit_binding(&mut g, fact(0, 4, 2), 0).is_err());
    assert!(commit_binding(&mut g, fact(0, 99, 2), 2).is_err());
    commit_binding(&mut g, fact(0, 4, 2), 2).unwrap();
    assert!(commit_binding(&mut g, fact(0, 2, 3), 3).is_err());
    let view = SlotView::of(&g);
    assert_eq!(view.binding_at(0, 0, 1).unwrap(), Some(fact(0, 2, 1)));
    assert_eq!(view.binding_at(0, 0, 3).unwrap(), Some(fact(0, 4, 2)));
    let rel = g.types.id("slot/0");
    g.add_edge(1, rel, 2, 1.).unwrap();
    assert!(SlotView::of(&g).binding_at(1, 0, 1).is_err());
    assert!(commit_binding(&mut g, fact(1, 4, 2), 3).is_err());
    let old = g.types.id("slot/history/0");
    g.remove_edges(0, old).unwrap();
    assert!(SlotView::of(&g).binding_at(0, 0, 3).is_err());
}

#[test]
fn aliases_and_self_edges_cannot_split_current_and_historical_reads() {
    for alias in ["slot/00", "slot/+0"] {
        let mut g = fixture(4);
        assert!(commit_binding(&mut g, fact(0, 0, 1), 2).is_err());
        let r = g.types.id(alias);
        g.add_edge(0, r, 2, 1.).unwrap();
        assert!(SlotView::of(&g).binding_at(0, 0, 2).is_err());
        assert!(commit_binding(&mut g, fact(0, 1, 2), 2).is_err());
        g.remove_edges(0, r).unwrap();
        // Equal words on distinct nodes remain legal.
        commit_binding(&mut g, fact(0, 1, 2), 2).unwrap();
        g.add_edge(0, r, 2, 3.).unwrap();
        assert!(SlotView::of(&g).binding_at(0, 0, 3).is_err());
        assert!(commit_binding(&mut g, fact(0, 3, 3), 2).is_err());
    }
}

#[test]
fn lexical_interventions_do_not_erase_bound_history() {
    use qlm_block::compose::slot_edit::{clear_slot, move_slot, set_slot};
    let mut g = fixture(4);
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    for n in 0..5 {
        g.set_attr(n, label, qlm_alu::Value::int(n as i64)).unwrap();
    }
    let cfg = cfg();
    commit_binding(&mut g, fact(0, 2, 1), 2).unwrap();
    commit_binding(&mut g, fact(0, 3, 2), 2).unwrap();
    set_slot(&mut g, &cfg, 1, 0, 4).unwrap();
    assert!(set_slot(&mut g, &cfg, 0, 0, 4).is_err());
    assert!(move_slot(&mut g, &cfg, 0, 0, 1).is_err());
    assert!(move_slot(&mut g, &cfg, 1, 0, 0).is_err());
    assert!(clear_slot(&mut g, &cfg, 0, 0).is_err());
    let view = SlotView::of(&g);
    assert_eq!(view.binding_at(0, 0, 1).unwrap(), Some(fact(0, 2, 1)));
    assert_eq!(view.binding_at(0, 0, 2).unwrap(), Some(fact(0, 3, 2)));
    assert_eq!(view.slots(1).unwrap()[&0].value, 4);
}

/// A binding the graph has no room for is refused with the write routine's typed refusal (a budget), not a message:
/// resource exhaustion stays distinguishable from a malformed history, and nothing is written.
#[test]
fn a_binding_over_the_graph_budget_is_a_typed_write_refusal() {
    use qlm_block::cycle::WriteRefusal;
    use qlm_block::slots::SlotWriteError;
    // no edge budget at all (max_edges counts per node)
    let mut g = fixture(0);
    let before = g.len();
    let e = commit_binding(&mut g, fact(0, 2, 1), 3).unwrap_err();
    assert!(
        matches!(e, SlotWriteError::Write(WriteRefusal::Budget(_))),
        "{e:?}"
    );
    assert_eq!(g.len(), before);
    assert!(
        (0..g.len()).all(|n| g.out_edges(n).is_empty()),
        "nothing written"
    );
}
