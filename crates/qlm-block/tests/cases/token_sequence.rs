//! Test-only graph surgery. Keep the text, model and physical rows fixed
//! during each edit. Rebuild no numerical rows on the treatment or undo.
use super::*;
use qlm_block::state::sequence::{IN_SENTENCE, PRECEDES};

fn chain(g: &mut qlm_block::state::Graph, order: &[usize]) {
    let next = g.types.get(PRECEDES).unwrap();
    for &n in order {
        g.remove_edges(n, next).unwrap();
    }
    for pair in order.windows(2).rev() {
        g.add_edge(pair[0], next, pair[1], 1.).unwrap();
    }
}

#[test]
fn allocation_permutation_and_relationship_controls() {
    let m = bench_data::model(Sizes::SMALL, false, 21);
    let mut all = m.clone();
    all.attention.selection = Selection::All;
    all.attention.weighting = Weighting::Softmax { temp: 1.0 };
    let run = |m: &Model, allocation: [usize; 5], active: bool| {
        let mut s = Session::new(m, Policy::Threshold, 10).unwrap();
        let text = [3, 11, 7, 3, 9];
        let mut order = [0; 5];
        for index in allocation {
            s.try_push_unscored(text[index]).unwrap();
            order[index] = s.token_graph().query();
        }
        let tg = s.token_graph();
        let graph = tg.graph();
        {
            let mut g = graph.borrow_mut();
            chain(&mut g, &order);
            for (i, &n) in order.iter().enumerate() {
                g.set_attr(n, tg.position_type(), qlm_alu::Value::int(i as u64))
                    .unwrap();
            }
            assert_eq!(g.token_sequence().unwrap(), order);
            assert_eq!(g.sentence_order(tg.sentence()).unwrap()[..], order);
        }
        assert_eq!(s.tokens(), text);
        let base = bits(&s.next_logits_uncached());
        let uses_first = s
            .next_logits()
            .1
            .iter()
            .any(|slot| slot.node == 0 && slot.weight != 0.);
        assert_eq!(uses_first, active);
        let mut swapped = order;
        swapped.swap(0, 1);
        chain(&mut graph.borrow_mut(), &swapped);
        assert_eq!(s.tokens(), [11, 3, 7, 3, 9]);
        let after_edit = bits(&s.next_logits().0);
        let moved = bits(&s.next_logits_uncached());
        assert!(after_edit == moved, "warm logits ignored a successor edit");
        assert_ne!(base, moved);
        chain(&mut graph.borrow_mut(), &order);
        let restored = bits(&s.next_state());
        assert_eq!(base, bits(&s.next_logits_uncached()));
        assert!(
            restored == bits(&s.next_state()),
            "warm readout input ignored restoration"
        );
        let (other, member) = {
            let mut g = graph.borrow_mut();
            let other = g
                .add_node(
                    NodeKind::Sentence,
                    qlm_block::state::Provenance {
                        mode: qlm_block::state::Mode::Observed,
                        by: None,
                        op: "other".into(),
                    },
                )
                .unwrap();
            let member = g.types.get(IN_SENTENCE).unwrap();
            g.remove_edges(order[0], member).unwrap();
            g.add_edge(order[0], member, other, 1.).unwrap();
            (other, member)
        };
        assert_eq!(
            graph.borrow().sentence_order(other).unwrap()[..],
            [order[0]]
        );
        assert_eq!(s.tokens(), text[1..]);
        let live = bits(&s.next_logits().0);
        let shortened = bits(&s.next_logits_uncached());
        assert!(live == shortened, "warm logits ignored sentence membership");
        if active {
            assert_ne!(base, shortened);
        } else {
            // The threshold policy gave the deleted occurrence no support.
            assert_eq!(base, shortened);
        }
        let mut g = graph.borrow_mut();
        g.remove_edges(order[0], member).unwrap();
        g.add_edge(order[0], member, tg.sentence(), 1.).unwrap();
        drop(g);
        assert_eq!(base, bits(&s.next_logits_uncached()));
        // A relation outside the read's vocabulary on the same Token.
        {
            let mut g = graph.borrow_mut();
            let unused = g.types.id("test.unused");
            g.add_edge(order[4], unused, order[0], 1.).unwrap();
        }
        assert_eq!(base, bits(&s.next_logits_uncached()));
        (base, moved, shortened)
    };
    run(&m, [0, 1, 2, 3, 4], false);
    let expected = run(&all, [0, 1, 2, 3, 4], true);
    assert_eq!(expected, run(&all, [4, 3, 2, 1, 0], true));
    assert_eq!(expected, run(&all, [3, 2, 4, 0, 1], true));
}

#[test]
fn malformed_sequence_and_edge_exhaustion_are_refused() {
    use qlm_block::token_graph::{budgets, new_graph, row_width};
    let m = bench_data::model(Sizes::SMALL, false, 21);
    let mut b = budgets(4, row_width(&m));
    b.max_edges = 1;
    let graph = new_graph(b);
    let mut tg = TokenGraph::on(&m, graph.clone(), 4).unwrap();
    tg.push(&m, 5).unwrap();
    let before = graph.borrow().clone();
    assert_eq!(tg.push(&m, 6), Err(StateError::Budget("max_edges")));
    assert_eq!(tg.len(), 1);
    assert_eq!(graph.borrow().len(), before.len());
    assert_eq!(graph.borrow().dense_values(), before.dense_values());
    assert_eq!(
        graph.borrow().token_sequence().unwrap(),
        before.token_sequence().unwrap()
    );

    let mut tg = TokenGraph::new(&m, 4).unwrap();
    let a = tg.push(&m, 5).unwrap();
    let b = tg.push(&m, 6).unwrap();
    let graph = tg.graph();
    let mut g = graph.borrow_mut();
    let next = g.types.get(PRECEDES).unwrap();
    g.remove_edges(a, next).unwrap();
    assert!(matches!(g.token_sequence(), Err(StateError::Malformed(_))));
    assert!(matches!(tg.node_at(&g, 0), Err(StateError::Malformed(_))));
    g.add_edge(a, next, b, 1.).unwrap();
    g.add_edge(b, next, a, 1.).unwrap();
    assert!(matches!(
        g.sentence_order(tg.sentence()),
        Err(StateError::Malformed(_))
    ));
    let before = (g.len(), g.dense_values());
    drop(g);
    assert!(matches!(tg.try_query(), Err(StateError::Malformed(_))));
    assert!(matches!(tg.push(&m, 7), Err(StateError::Malformed(_))));
    assert_eq!(
        before,
        (graph.borrow().len(), graph.borrow().dense_values())
    );
    assert!(matches!(
        m.route_on_graph(&tg, &Policy::Threshold),
        Err(StateError::Malformed(_))
    ));
}

#[test]
fn settlement_cannot_forge_or_clear_sequence() {
    use qlm_block::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
    let m = bench_data::model(Sizes::SMALL, false, 21);
    let mut s = Session::new(&m, Policy::Threshold, 10).unwrap();
    s.try_push_unscored(3).unwrap();
    let tg = s.token_graph();
    let token = tg.query();
    let graph = tg.graph();
    let mut g = graph.borrow_mut();
    for name in [IN_SENTENCE, PRECEDES, "sequence.future"] {
        for w in [
            GraphWrite::Edge {
                from: Place::Token,
                to: Place::Token,
                relation: name.into(),
                weight: 1.,
            },
            GraphWrite::RemoveEdges {
                from: Place::Token,
                relation: name.into(),
            },
        ] {
            let before = GraphWrite::Edge {
                from: Place::Token,
                to: Place::Token,
                relation: "should.never.exist".into(),
                weight: 1.,
            };
            assert_eq!(
                apply_writes(&mut g, Some(token), &[before, w]),
                Err(WriteRefusal::ReservedSequence)
            );
            assert!(g.types.get("should.never.exist").is_none());
            assert_eq!(g.token_sequence().unwrap(), vec![token]);
        }
    }
}

#[test]
fn documents_and_stories_record_one_reason_per_unresolved_occurrence() {
    use qlm_block::compose::Document;
    use qlm_block::state::{Mode, StateBudgets};
    let m = bench_data::model(Sizes::SMALL, false, 21);
    let stream = [2, 2, m.end(), 2, m.end()];
    let max_tokens = stream.len();
    let budgets = StateBudgets {
        max_nodes: 0,
        max_edges: 1,
        max_dense_values: 0,
    };
    let mut doc = Document::new(budgets);
    let graph =
        token_graph::new_graph(token_graph::budgets(max_tokens, token_graph::row_width(&m)));
    let mut accepted = Document::with_token_nodes(graph.clone());
    let mut story = StorySession::on_graph(
        &m,
        Policy::Threshold,
        StoryLimits { max_tokens },
        graph.clone(),
    )
    .unwrap();
    for (i, tok) in stream.into_iter().enumerate() {
        doc.push(tok as u32).unwrap();
        if i % 2 == 0 {
            story.push_unscored_from(tok, Mode::Observed).unwrap();
        } else {
            story.push_from(tok, Mode::Statistical).unwrap();
        }
        let before = graph.borrow().mutation_revision();
        accepted.push(tok as u32).unwrap();
        assert_eq!(graph.borrow().mutation_revision(), before);
        assert_eq!(accepted.tokens(), doc.tokens());
        check_unresolved(&doc.graph(), i + 1);
        check_unresolved(&graph.borrow(), i + 1);
    }
    let mut replay = Document::new(budgets);
    for id in doc.tokens() {
        replay.push(id).unwrap();
    }
    assert_eq!(
        doc.graph().first_difference(&replay.graph(), &|_| false),
        None
    );
    assert_eq!(
        doc.graph().mutation_revision(),
        replay.graph().mutation_revision()
    );
}
