//! Supplied bindings, addressed through identity: equal words on distinct Entity nodes are distinct sources, read per
//! Entity (`paths_from`). A word-keyed read of a word several Entities carry is refused (C3, S2a: one referent, never
//! a pool or the first match). Every binding is a version node (C2): recency is the version's revision, never an edge
//! weight.
use qlm_block::slots::{commit_binding, Binding, SlotView, SlotWriteError};
use qlm_block::SlotConfig;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};

/// The live versions each slot keeps here.
const VERSIONS: usize = 3;
/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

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
    // Word 1 labels two Entities (Token 0 carries the label too, and is never a referent): a word-keyed read takes
    // one referent, so it refuses rather than pool the namesakes or take the first.
    let two = SlotWriteError::Ambiguous {
        word: 1,
        candidates: 2,
    };
    assert_eq!(view.contains(1).unwrap_err(), two);
    assert_eq!(view.slots(1).unwrap_err(), two);
    assert!(view.weights(&[1], &cfg, &[], 1).is_err());
    assert!(view
        .transition(1, &[2], &cfg, 3, (VERSIONS as u32, &IDENTITY))
        .is_err());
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
        .transition(1, &[2], &cfg, 3, (VERSIONS as u32, &IDENTITY))
        .is_err());
    // Edit only a relationship: entity 2 now holds 3, a new version. Equal output, different causal witness.
    bind(&mut g, 2, 0, 3, 3);
    let view = SlotView::of(&g);
    assert!(view.weights(&[1], &cfg, &[], 1).is_err());
    assert_eq!(
        view.paths_from(2, &cfg, &[], 1).unwrap()[0].destination(),
        3
    );
    g.set_attr(2, label, qlm_alu::Value::int(6)).unwrap();
    let view = SlotView::of(&g);
    assert_eq!(view.candidates(1), [1]);
    assert_eq!(
        view.weights(&[1], &cfg, &[], 1).unwrap(),
        [(2, 0.5), (3, 1.)]
    );
    assert_eq!(
        view.paths_from(2, &cfg, &[], 1).unwrap()[0].destination(),
        3
    );
}

/// LI-1a. Mention 1 resolves to Entity 2, while the only Entity labelled
/// 1 holds a different value. Losing the mention head must not transfer
/// demand to the namesake. A raw graph edit models a damaged link.
#[test]
fn removing_the_only_identity_never_reads_the_namesakes_value() {
    use qlm_block::cycle::{
        apply_writes,
        identity::{revision, IdentityReason},
        GraphWrite, Place,
    };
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
        max_nodes: 16,
        max_edges: 40,
        max_dense_values: 0,
    });
    qlm_block::slots::declare_relations(&mut g, &[qlm_block::slots::Declared::SlotClasses(1)]);
    g.add(1);
    let mention = g.token_nodes()[0];
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    for w in 1..=5 {
        let n = g
            .add_node(
                NodeKind::Entity,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "supplied".into(),
                },
            )
            .unwrap();
        assert_eq!(n, w);
        g.set_attr(n, label, qlm_alu::Value::int(w as i64)).unwrap();
    }
    bind(&mut g, 1, 0, 3, 1);
    bind(&mut g, 2, 0, 4, 1);
    bind(&mut g, 5, 0, 2, 1);
    let excluded = |g: &Graph| SlotView::of(g).weights(&[5], &cfg, &[1], 1);
    let independent = |g: &Graph| SlotView::of(g).weights(&[5], &cfg, &[], 1);
    assert_eq!(excluded(&g).unwrap(), [(2, 1.)]);
    let read = |g: &Graph| SlotView::of(g).weights(&[1], &cfg, &[], 1);
    assert_eq!(read(&g).unwrap(), [(3, 1.)]); // unexamined lexical control
    apply_writes(
        &mut g,
        None,
        &[GraphWrite::Identity {
            mention: Place::Node(mention),
            candidates: vec![(Place::Node(2), 1., IdentityReason::Asserted)],
        }],
    )
    .unwrap();
    let head = revision(&g, mention).unwrap().unwrap();
    let rel = g.types.get("identity").unwrap();
    assert_eq!(read(&g).unwrap(), [(4, 1.)]);
    assert!(excluded(&g).unwrap().is_empty());
    assert_eq!(independent(&g).unwrap(), [(2, 1.)]);
    // A start is also excluded from every other start's destinations.
    // With both starts present, 5 must not offer the referent of 1.
    let mixed = |g: &Graph, focus: &[u32]| SlotView::of(g).weights(focus, &cfg, &[], 1);
    for words in [[1, 5], [5, 1]] {
        assert_eq!(mixed(&g, &words).unwrap(), [(4, 1.)]);
    }
    let mut sham = g.clone();
    let unrelated = sham.types.id("control");
    sham.add_edge(mention, unrelated, 1, 1.).unwrap();
    assert_eq!(sham.remove_edges(mention, unrelated).unwrap(), 1);
    assert_eq!(read(&sham), read(&g));
    assert_eq!(g.remove_edges(mention, rel).unwrap(), 1);
    for words in [[1, 5], [5, 1]] {
        assert!(mixed(&g, &words).is_err(), "lost exclusion for {words:?}");
    }
    for raw in [-1, 65536] {
        let mut bad = g.clone();
        let field = bad
            .types
            .get(qlm_block::slots::versions::names::RELATION)
            .unwrap();
        bad.set_attr(head, field, qlm_alu::Value::int(raw)).unwrap();
        assert!(
            read(&bad).is_err(),
            "malformed history selected the namesake"
        );
        assert!(excluded(&bad).is_err());
        assert_eq!(independent(&bad), independent(&g));
    }
    assert_eq!(SlotView::of(&g).candidates(1), [1]);
    assert_eq!(
        SlotView::of(&g).paths_from(1, &cfg, &[], 1).unwrap()[0].destination(),
        3
    );
    assert!(excluded(&g).is_err(), "detachment lifted the exclusion");
    assert_eq!(independent(&g).unwrap(), [(2, 1.)]);
    let lost = read(&g);
    assert!(
        lost.as_ref().is_ok_and(Vec::is_empty),
        "namesake supplied an unrelated value: {lost:?}"
    );
    // The damaged exclusion stays closed across an unrelated edit.
    let other = g.types.id("control");
    g.add_edge(mention, other, 1, 1.).unwrap();
    assert!(excluded(&g).is_err());
    assert!(mixed(&g, &[5, 1]).is_err());
    assert_eq!(independent(&g).unwrap(), [(2, 1.)]);
    g.remove_edges(mention, other).unwrap();
    g.add_edge(mention, rel, head, 1.).unwrap();
    for words in [[1, 5], [5, 1]] {
        assert_eq!(mixed(&g, &words).unwrap(), [(4, 1.)]);
    }
    assert_eq!(read(&g).unwrap(), [(4, 1.)]);
    assert!(excluded(&g).unwrap().is_empty());
    assert_eq!(independent(&g).unwrap(), [(2, 1.)]);
}
