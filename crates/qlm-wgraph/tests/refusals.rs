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
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(budgets(max_nodes, max_edges, dense));
    g
}

/// A token graph with one word pass, budgets set, and two tokens added.
fn tokens() -> Graph {
    let mut lift = LiftTable::default();
    lift.map.insert((1, 1), 3.0);
    let ops = [Op::new("w", "w", ValueKind::Word)];
    let mut g = Graph::new(&ops, vec![lift], vec![0; 10], 9, true, Predict::Final);
    g.set_state_budgets(budgets(8, 4, 0));
    g.add(1);
    g.add(1);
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
fn a_token_feature_write_is_refused_inside_a_region() {
    let mut g = tokens();
    let tok = g.current().unwrap();
    let t = g.types.id("x");
    let reg = g.open_region(budgets(4, 4, 0)).unwrap();
    let f: Features = [(7, 0.5)].into_iter().collect();
    assert!(matches!(g.write(tok, t, &f), Err(StateError::Malformed(_))));
    g.discard_region(&reg).unwrap();
    assert!(g.features(tok, "x").is_empty());
    // outside a region the same write is accepted
    g.write(tok, t, &f).unwrap();
    assert_eq!(g.features(tok, "x").get(&7), Some(&0.5));
}

#[test]
fn a_token_feature_write_is_refused_on_a_typed_node_and_a_missing_node() {
    let mut lift = LiftTable::default();
    lift.map.insert((5, 5), 3.0);
    let ops = [Op::new("w", "w", ValueKind::Successor)];
    let mut g = Graph::new(&ops, vec![lift], vec![0; 10], 9, true, Predict::Final);
    g.set_state_budgets(budgets(8, 4, 0));
    g.add(1);
    let r = g.add_node(NodeKind::Result, prov()).unwrap();
    let w = g.types.get("w").unwrap();
    let f: Features = [(5, 1.0)].into_iter().collect();
    assert!(matches!(g.write(r, w, &f), Err(StateError::Malformed(_))));
    assert_eq!(g.write(99, w, &f), Err(StateError::NoNode(99)));
    // the typed node never entered the token index: prediction runs and addresses nothing on it
    g.add(5);
    assert!(g.run().iter().all(|&(n, _)| n != r));
}

#[test]
fn the_token_passes_are_refused_inside_a_region() {
    let mut g = tokens();
    let cur = g.current().unwrap();
    let p_uni = vec![0.1; 10];
    let reg = g.open_region(budgets(4, 4, 0)).unwrap();
    assert!(g.run().is_empty());
    let d = g.dist(&p_uni);
    assert!(d.explicit.is_empty() && d.rest == 0.0);
    let len = g.len();
    assert!(g.story_probs(&[1, 2], &p_uni).is_empty());
    assert_eq!(g.len(), len);
    g.discard_region(&reg).unwrap();
    assert!(g.features(cur, "p1").is_empty());
    // closed: the passes write the current token as before
    assert!(!g.run().is_empty());
    assert!(!g.features(cur, "p1").is_empty());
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
    assert!(g.features(n, "w").is_empty());
    assert_eq!(g.discarded(n, "w"), 0.0);
    assert_eq!(g.successor(n), None);
    assert_eq!(g.successor(5), None);
    let mut t = tokens();
    let w = t.types.get("w").unwrap();
    assert!(t.address_from(99, w, w, &LiftTable::default()).is_empty());
}

#[test]
fn nonfinite_token_writes_are_atomic() {
    let mut g = tokens();
    let tok = g.current().unwrap();
    let t = g.types.id("x");
    g.write(tok, t, &[(7, 0.5)].into_iter().collect()).unwrap();
    let before = g.features(tok, "x").clone();
    for weight in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let f: Features = [(8, 0.25), (7, weight)].into_iter().collect();
        assert_eq!(g.write(tok, t, &f), Err(StateError::Weight));
        assert_eq!(g.features(tok, "x"), before);
    }
}

/// W03: what follows a token is read from the next token, so an edit of its word is seen by a value read and by the
/// prediction. A typed node between the two is not what follows.
#[test]
fn what_follows_a_token_is_the_next_tokens_word_after_an_edit() {
    let built = |words: [i64; 3]| {
        let mut lift = LiftTable::default();
        lift.map.insert((1, 1), 3.0);
        let ops = [Op::new("w", "w", ValueKind::Successor)];
        let mut g = Graph::new(&ops, vec![lift], vec![0; 10], 9, true, Predict::Final);
        g.set_state_budgets(budgets(8, 4, 0));
        g.add(words[0]);
        g.add_node(NodeKind::Entity, prov()).unwrap();
        g.add(words[1]);
        g.add(words[2]);
        g
    };
    let mut g = built([1, 2, 1]);
    let [first, second, last] = *g.token_nodes() else {
        panic!()
    };
    assert_eq!(second, first + 2);
    assert_eq!(g.successor(first), Some(2));
    assert_eq!((g.successor(first + 1), g.successor(last)), (None, None));
    let before = g.clone().dist(&[0.1; 10]);
    // the word is now mostly 5: a feature write keeps the heavier one first
    let w = g.types.get("w").unwrap();
    g.write(second, w, &[(5, 9.0)].into_iter().collect())
        .unwrap();
    assert_eq!(g.token(second), Some(5));
    assert_eq!(g.successor(first), Some(5));
    let after = g.dist(&[0.1; 10]);
    let p = |d: &qlm_wgraph::Dist, y| d.prob(y, &[0.1; 10]);
    assert!(p(&before, 2) > p(&before, 5));
    assert_eq!((p(&after, 5), p(&after, 2)), (p(&before, 2), p(&before, 5)));
    // the same graph as one that was written with the word from the start
    assert_eq!(built([1, 5, 1]).dist(&[0.1; 10]).explicit, after.explicit);
    // a write can leave the next token without a word: it is still addressed, and there is nothing to read
    let mut emptied = built([1, 2, 1]);
    (emptied.write(second, w, &[(2, -1.0)].into_iter().collect())).unwrap();
    assert_eq!(
        (emptied.token(second), emptied.successor(first)),
        (None, None)
    );
    let nothing = emptied.dist(&[0.1; 10]);
    assert!(
        nothing.explicit.is_empty() && nothing.rest == 1.0,
        "{nothing:?}"
    );
    assert_eq!(emptied.run()[0].0, first);
    assert!(emptied.features(last, "p1").is_empty());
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
