//! Supplied bindings, addressed through identity: equal words on distinct Entity nodes are distinct sources, and the
//! observable projection retains the maximum over them, never a sum. Every binding is a version node (C2): recency is
//! the version's revision, never an edge weight.
use qlm_block::slots::{commit_binding, Binding, SlotView};
use qlm_block::SlotConfig;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};

/// The live versions each slot keeps here.
const VERSIONS: usize = 3;

fn bind(g: &mut Graph, source: usize, class: u32, target: usize, revision: u64) {
    let b = Binding {
        source,
        class,
        target,
        revision,
    };
    commit_binding(g, b, VERSIONS).unwrap();
}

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
    // five entities and one version node per binding (four); per node at most its two slots, or a version's edges
    g.set_state_budgets(StateBudgets {
        max_nodes: 9,
        max_edges: qlm_block::slots::VERSION_EDGES,
        max_dense_values: 0,
    });
    // the classes this test binds (0 and 1): declared relations, as a stage declares its own
    qlm_block::slots::declare_relations(&mut g, &[qlm_block::slots::Declared::SlotClasses(2)]);
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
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
    // entity 1 (word 1) holds 3 (word 2) at revision 1 and 5 (word 3) at revision 2; entity 2 (word 1) holds 4
    bind(&mut g, 1, 0, 3, 1);
    bind(&mut g, 1, 1, 5, 2);
    bind(&mut g, 2, 0, 4, 2);
    let view = SlotView::of(&g);
    assert_eq!(view.candidates(1), [1, 2]);
    assert!(view.candidates(7).is_empty());
    // Token 0 shadows the lexical index but cannot supply a binding.
    assert!(!view.contains(1).unwrap());
    assert!(view.slots(1).unwrap().is_none());
    assert_eq!(view.weights(&[1], &cfg, &[]), [(2, 1.), (3, 1.)]);
    assert!(view.transition(1, &[2], &cfg, 3, VERSIONS as u32).is_err());
    // recency by revision: entity 1's class-0 version is one tick older than its newest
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
    g.set_attr(0, label, qlm_alu::Value::int(7)).unwrap();
    assert!(SlotView::of(&g)
        .transition(1, &[2], &cfg, 3, VERSIONS as u32)
        .is_err());
    // Edit only a relationship: entity 2 now holds 3, a new version. Equal output, different causal witness.
    bind(&mut g, 2, 0, 3, 3);
    let view = SlotView::of(&g);
    assert_eq!(view.weights(&[1], &cfg, &[]), [(2, 1.), (3, 1.)]);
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
