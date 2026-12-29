//! Refusals that keep the working graph's contracts: references must name nodes, token-feature writes and the
//! token passes respect regions, non-finite scores are never ranked, and reads by id never panic.

use qlm_alu::Value as Exact;
use qlm_block::cycle::begin_sentence;
use qlm_block::state::*;

fn prov() -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "t".into(),
    }
}

fn budgets(max_nodes: usize, max_edges: usize, max_dense_values: usize) -> StateBudgets {
    StateBudgets {
        max_nodes,
        max_edges,
        max_dense_values,
    }
}

fn typed(max_nodes: usize, max_edges: usize, dense: usize) -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(budgets(max_nodes, max_edges, dense));
    g
}

#[test]
fn a_ref_attribute_must_name_a_node_in_the_graph() {
    let mut g = typed(16, 4, 0);
    let a = g.add_node(NodeKind::Entity, prov()).unwrap();
    let r = g.types.id("ref");
    // node 3 does not exist: refused as add_edge refuses it, and nothing is written
    assert_eq!(
        g.set_attr(a, r, Exact::Ref(qlm_alu::NodeId::from_index(3))),
        Err(StateError::NoNode(3))
    );
    assert_eq!(g.attr(a, r), None);
    assert!(g
        .with_attr(r, &Exact::Ref(qlm_alu::NodeId::from_index(3)))
        .is_empty());
    // a reference to an existing node is kept, and follows a commit's compaction
    let reg = g.open_region(budgets(8, 4, 0)).unwrap();
    let _x = g.add_node(NodeKind::Result, prov()).unwrap();
    let y = g.add_node(NodeKind::Result, prov()).unwrap();
    let z = g.add_node(NodeKind::Result, prov()).unwrap();
    g.set_attr(z, r, Exact::Ref(qlm_alu::NodeId::from_index(y)))
        .unwrap();
    let m = g.commit_region(&reg, &[z]).unwrap();
    let (y2, z2) = (m.get(y).unwrap(), m.get(z).unwrap());
    assert_eq!(
        g.attr(z2, r),
        Some(&Exact::Ref(qlm_alu::NodeId::from_index(y2)))
    );
}

#[test]
fn reads_by_a_stale_or_out_of_range_id_do_not_panic() {
    let mut g = typed(8, 4, 0);
    let reg = g.open_region(budgets(4, 4, 0)).unwrap();
    let n = g.add_node(NodeKind::Result, prov()).unwrap();
    g.discard_region(&reg).unwrap();
    assert_eq!(g.token(n), None);
}

/// A sentence needs room for its node and for the order edge out of the open sentence. With the open sentence's
/// edges used up, the check and the writer refuse alike, with a typed budget, and nothing is written.
#[test]
fn a_sentence_is_refused_when_the_open_sentence_has_no_room_for_the_order_edge() {
    let mut g = typed(8, 1, 0);
    let first = begin_sentence(&mut g, "t").unwrap();
    assert_eq!(g.room_for_sentence(), Ok(Some(first)));
    let other = g.add_node(NodeKind::Entity, prov()).unwrap();
    let r = g.types.id("r");
    g.add_edge(first, r, other, 1.0).unwrap();
    let before = (
        g.nodes_of(NodeKind::Sentence).len(),
        g.outgoing(first).as_slice().len(),
    );
    assert_eq!(g.room_for_sentence(), Err(StateError::Budget("max_edges")));
    assert_eq!(
        begin_sentence(&mut g, "t"),
        Err(StateError::Budget("max_edges"))
    );
    assert_eq!(
        (
            g.nodes_of(NodeKind::Sentence).len(),
            g.outgoing(first).as_slice().len()
        ),
        before
    );
    assert_eq!(g.open_sentence(), Ok(Some(first)));
}

/// The open sentence is the one Sentence with no successor in sentence order. Sentences written without the order
/// (two with no successor) or in a cycle (none without one) are malformed, and no sentence is begun on them.
#[test]
fn a_broken_sentence_order_is_refused() {
    let malformed = StateError::Malformed("expected one open sentence");
    // two sentences, neither ordered after the other
    let mut g = typed(8, 2, 0);
    g.add_node(NodeKind::Sentence, prov()).unwrap();
    g.add_node(NodeKind::Sentence, prov()).unwrap();
    assert_eq!(g.open_sentence(), Err(malformed.clone()));
    assert_eq!(g.room_for_sentence(), Err(malformed.clone()));
    assert_eq!(begin_sentence(&mut g, "t"), Err(malformed.clone()));
    assert_eq!(g.nodes_of(NodeKind::Sentence).len(), 2);
    // a cycle: each sentence has a successor, so none is open
    let mut g = typed(8, 2, 0);
    let a = begin_sentence(&mut g, "t").unwrap();
    let b = begin_sentence(&mut g, "t").unwrap();
    let next = g.types.id(sequence::NEXT_SENTENCE);
    g.add_edge(b, next, a, 1.0).unwrap();
    assert_eq!(g.open_sentence(), Err(malformed.clone()));
    assert_eq!(begin_sentence(&mut g, "t"), Err(malformed));
    assert_eq!(g.nodes_of(NodeKind::Sentence).len(), 2);
}

/// W03: the Token nodes keep text order. A typed node between two of them is not one of them.
#[test]
fn typed_nodes_do_not_interrupt_the_token_order() {
    let mut g = typed(8, 4, 0);
    g.add(1);
    let between = g.add_node(NodeKind::Entity, prov()).unwrap();
    g.add(2);
    g.add(3);
    let [first, second, last] = *g.token_nodes() else {
        panic!()
    };
    assert_eq!((second, g.current()), (first + 2, Some(last)));
    assert_eq!(
        [first, second, last].map(|n| g.token(n)),
        [1, 2, 3].map(Some)
    );
    assert_eq!(g.token(between), None);
}
