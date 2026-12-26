//! Directed membership and physical slots have independent orders.
use qlm_wgraph::{
    sequence::{IN_SENTENCE, PRECEDES},
    state::WriteWork,
    Graph, Mode, NodeKind, Predict, Provenance, StateBudgets, StateError,
};

#[test]
fn typed_rows_survive_ambiguous_uses_rollback_and_reordered_tokens() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 16,
        max_dense_values: 0,
    });
    for _ in 0..3 {
        g.add(7);
    }
    let t = g.token_nodes().to_vec();
    let s = g
        .add_node(
            NodeKind::Sentence,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: String::new(),
            },
        )
        .unwrap();
    let member = g.types.id(IN_SENTENCE);
    let next = g.types.id(PRECEDES);
    let other = g.types.id("unrelated");
    let order = [t[2], t[0], t[1]];
    for &n in &t {
        g.add_edge(n, other, n, 1.).unwrap();
        g.add_edge(n, member, s, 1.).unwrap();
        g.add_edge(n, other, n, 2.).unwrap();
    }
    for pair in order.windows(2) {
        g.add_edge(pair[0], next, pair[1], 1.).unwrap();
    }
    let a = order[0];
    let check = |graph: &Graph| {
        assert_eq!(graph.token_sequence().unwrap(), order);
        assert_eq!(graph.sentence_order(s).unwrap(), order);
        assert_eq!(graph.sentence_of(a).unwrap(), s);
        let mut uses = graph.relation_edges(a, other);
        assert_eq!(uses.len(), 2);
        assert_eq!(uses.next_back().unwrap().weight, 2.);
        assert_eq!(uses.next().unwrap().weight, 1.);
        let visits = graph.relation_visits_from(a, [Some(other), None, Some(other)], 1);
        assert_eq!(
            visits.map(|e| e.map(|v| v.weight)).collect::<Vec<_>>(),
            [None, Some(2.), None]
        );
    };
    check(&g);
    let before = g.mutation_revision();
    for (rel, dst) in [(member, s), (next, order[1])] {
        let mut work = WriteWork::default();
        let result: Result<(), _> = g.try_typed(64, &mut work, |mut tx| {
            assert_eq!(tx.remove_edges(a, other)?, 2);
            tx.add_edge(a, rel, dst, 1.)?;
            assert_eq!(tx.relation_edges(a, rel).len(), 2);
            assert!(matches!(
                tx.sentence_order(s),
                Err(StateError::Malformed(_))
            ));
            Err(StateError::Malformed("abort"))
        });
        assert_eq!(result, Err(StateError::Malformed("abort")));
        assert_eq!(g.mutation_revision(), before);
        check(&g);
    }
    g.remove_edges(a, next).unwrap();
    assert!(g.token_sequence().is_err());
    g.add_edge(a, next, order[1], 1.).unwrap();
    check(&g);
}

#[test]
fn a_fork_discards_the_local_prefix_even_when_all_words_are_equal() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 4,
        max_dense_values: 0,
    });
    for _ in 0..3 {
        g.add(7);
    }
    let ids = g.token_nodes().to_vec();
    let next = g.types.id(PRECEDES);
    for &n in &ids[1..] {
        g.add_edge(ids[0], next, n, 1.).unwrap();
    }
    // An observer may see the head before the second outgoing link.
    // The fold cannot release its accumulator on this error.
    let mut observed = vec![];
    let result = g.fold_tokens(Vec::new(), |prefix, n| {
        prefix.push(n);
        observed.push(n)
    });
    assert_eq!(observed, [ids[0]]);
    let error = StateError::Malformed("expected one linear Token sequence");
    assert_eq!(result, Err(error.clone()));
    assert_eq!(g.token_sequence(), Err(error));
}
