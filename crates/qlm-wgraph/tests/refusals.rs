//! Refusals that keep the working graph's contracts: references must name nodes, token-feature writes and the
//! token passes respect regions, non-finite scores are never ranked, and reads by id never panic.

use qlm_alu::Value as Exact;
use qlm_wgraph::*;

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
fn dense_bilinear_refuses_a_non_finite_score() {
    let mut g = typed(8, 4, 64);
    let d = g.declare_dense("d", 1).unwrap();
    let q = g.add_node(NodeKind::Result, prov()).unwrap();
    let a = g.add_node(NodeKind::Result, prov()).unwrap();
    let b = g.add_node(NodeKind::Result, prov()).unwrap();
    g.set_dense(q, d, &[1e300]).unwrap();
    g.set_dense(a, d, &[1.0]).unwrap();
    g.set_dense(b, d, &[0.0]).unwrap(); // (1e300 · 1e10) = inf, times (0 · 1e10) = 0: NaN
    let m = Matrix::new(1, 1, vec![1e10]).unwrap();
    let addr = DenseBilinear {
        q: d,
        k: d,
        qmap: &m,
        kmap: &m,
        bias: None,
        causal: false,
    };
    assert_eq!(addr.scores(&g, q), Err(StateError::Weight));
    assert_eq!(addr.address(&mut g, q), Err(StateError::Weight));
}

#[test]
fn normalise_refuses_non_finite_scores() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let xs = [(1, 0.5), (2, bad)];
        for norm in [
            Norm::Raw,
            Norm::Sum,
            Norm::TopK(1),
            Norm::Softmax { temperature: 1.0 },
        ] {
            assert!(normalise(&xs, norm).is_err(), "{bad} {norm:?}");
        }
    }
}

#[test]
fn reads_by_a_stale_or_out_of_range_id_do_not_panic() {
    let mut g = typed(8, 4, 0);
    let reg = g.open_region(budgets(4, 4, 0)).unwrap();
    let n = g.add_node(NodeKind::Result, prov()).unwrap();
    g.discard_region(&reg).unwrap();
    assert_eq!(g.token(n), None);
    assert_eq!(g.successor(n), None);
    assert_eq!(g.successor(5), None);
}

/// A sentence needs room for its node and for the order edge out of the open sentence. With the open sentence's
/// edges used up, the check and the writer refuse alike, with a typed budget, and nothing is written.
#[test]
fn a_sentence_is_refused_when_the_open_sentence_has_no_room_for_the_order_edge() {
    let mut g = typed(8, 1, 0);
    let first = g.begin_sentence("t").unwrap();
    assert_eq!(g.room_for_sentence(), Ok(Some(first)));
    let other = g.add_node(NodeKind::Entity, prov()).unwrap();
    let r = g.types.id("r");
    g.add_edge(first, r, other, 1.0).unwrap();
    let before = (g.nodes_of(NodeKind::Sentence).len(), g.out_degree(first));
    assert_eq!(g.room_for_sentence(), Err(StateError::Budget("max_edges")));
    assert_eq!(g.begin_sentence("t"), Err(StateError::Budget("max_edges")));
    assert_eq!(
        (g.nodes_of(NodeKind::Sentence).len(), g.out_degree(first)),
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
    assert_eq!(g.begin_sentence("t"), Err(malformed.clone()));
    assert_eq!(g.nodes_of(NodeKind::Sentence).len(), 2);
    // a cycle: each sentence has a successor, so none is open
    let mut g = typed(8, 2, 0);
    let a = g.begin_sentence("t").unwrap();
    let b = g.begin_sentence("t").unwrap();
    let next = g.types.id(sequence::NEXT_SENTENCE);
    g.add_edge(b, next, a, 1.0).unwrap();
    assert_eq!(g.open_sentence(), Err(malformed.clone()));
    assert_eq!(g.begin_sentence("t"), Err(malformed));
    assert_eq!(g.nodes_of(NodeKind::Sentence).len(), 2);
}

/// W03: what follows a Token is the next Token's word. A typed node between the two is not what follows.
#[test]
fn what_follows_a_token_is_the_next_tokens_word() {
    let mut g = typed(8, 4, 0);
    g.add(1);
    let between = g.add_node(NodeKind::Entity, prov()).unwrap();
    g.add(2);
    g.add(3);
    let [first, second, last] = *g.token_nodes() else {
        panic!()
    };
    assert_eq!((second, g.current()), (first + 2, Some(last)));
    assert_eq!(g.successor(first), Some(2));
    assert_eq!(g.successor(second), Some(3));
    assert_eq!((g.successor(between), g.successor(last)), (None, None));
    assert_eq!((g.token(between), g.token(second)), (None, Some(2)));
}
