//! Supplied bindings. Keep bound witnesses out of legacy lexical settlement.
use qlm_block::slots::SlotView;
use qlm_block::SlotConfig;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};
#[test]
fn bound_slot_paths_follow_identity_before_word_projection() {
    let cfg = SlotConfig {
        slot_of: vec![0; 8],
        value: vec![true; 8],
        addressable: vec![true; 8],
        recency: 0.5,
        rho: 0.,
        carry: false,
        consume: false,
    };
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 5,
        max_edges: 2,
        max_dense_values: 0,
    });
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    let r = g.types.id("slot/0");
    let s = g.types.id("slot/1");
    g.add(1);
    g.set_attr(0, label, qlm_alu::Value::int(1)).unwrap();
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
    g.add_edge(1, r, 3, 1.).unwrap();
    g.add_edge(1, s, 5, 2.).unwrap();
    g.add_edge(2, r, 4, 2.).unwrap();
    let view = SlotView::of(&g);
    assert_eq!(view.candidates(1), [1, 2]);
    assert!(view.candidates(7).is_empty());
    // Token 0 shadows both namesakes in the legacy word index. The new
    // candidate API must skip it, without feeding pooled weights to settlement.
    assert!(view.weights(&[1], &cfg, &[]).is_empty());
    assert_eq!(view.paths_from(1, &cfg, &[], 2).unwrap()[0].weight, 0.5);
    assert_eq!(view.paths_from(2, &cfg, &[], 1).unwrap()[0].weight, 1.);
    assert!(view.paths_from(2, &cfg, &[4], 1).unwrap().is_empty());
    assert_eq!(
        view.paths_from(1, &cfg, &[], 2).unwrap()[0].destination(),
        3
    );
    assert_eq!(
        view.paths_from(2, &cfg, &[], 1).unwrap()[0].destination(),
        4
    );
    assert!(view.paths_from(0, &cfg, &[], 2).is_err());
    assert!(view.paths_from(1, &cfg, &[], 1).is_err());
    // Removing the shadow exposes the first legacy focus. Never transfer
    // node 4's higher score onto the word that resolves to node 3.
    g.set_attr(0, label, qlm_alu::Value::int(7)).unwrap();
    assert_eq!(
        SlotView::of(&g).weights(&[1], &cfg, &[]),
        [(2, 0.5), (3, 1.)]
    );
    // Edit only a relationship. Equal output, different causal witness.
    g.set_edge(2, r, 3, 2.).unwrap();
    let view = SlotView::of(&g);
    assert_eq!(view.weights(&[1], &cfg, &[]), [(2, 0.5), (3, 1.)]);
    assert_eq!(
        view.paths_from(2, &cfg, &[], 1).unwrap()[0].destination(),
        3
    );
    g.set_attr(2, label, qlm_alu::Value::int(6)).unwrap();
    let view = SlotView::of(&g);
    assert_eq!(view.candidates(1), [1]);
    assert_eq!(view.weights(&[1], &cfg, &[]), [(2, 0.5), (3, 1.)]);
    assert_eq!(
        view.paths_from(2, &cfg, &[], 1).unwrap()[0].destination(),
        3
    );
}
