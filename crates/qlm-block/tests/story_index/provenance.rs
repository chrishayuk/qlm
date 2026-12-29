use super::*;
use qlm_block::story::IndexMismatch;
use qlm_block::token_graph::{budgets, new_graph, row_width};

/// Two sentences with the same words can exchange admission without changing any counts.
/// Use a retained handle to simulate a stale cache, never as a supported session edit.
#[test]
fn memory_checks_its_sources_against_current_sentence_origins() {
    let m = model();
    let observed = || rules(&[(Observed, Admit::All)]);
    for sentences in [1, 2] {
        for (policy, stale) in [
            (None, false),
            (
                Some(StoryAdmission {
                    story_read: observed(),
                    memory: observed(),
                }),
                true,
            ),
            (
                Some(StoryAdmission {
                    story_read: None,
                    memory: observed(),
                }),
                true,
            ),
            (
                Some(StoryAdmission {
                    story_read: None,
                    memory: rules(&[(Observed, Admit::All), (Statistical, Admit::Last(1))]),
                }),
                false,
            ),
        ] {
            let make = |a, b| {
                let graph = new_graph(budgets(LIMITS.max_tokens, row_width(&m)));
                let mut s =
                    StorySession::on_graph(&m, Policy::Threshold, LIMITS, graph.clone()).unwrap();
                if let Some(p) = &policy {
                    s = s.with_admission(p.clone());
                }
                for mode in [a, b].into_iter().take(sentences) {
                    for word in [1, 2, 3, 4, m.end()] {
                        s.push_unscored_from(word, mode).unwrap();
                    }
                }
                s.push_unscored_from(2, Observed).unwrap();
                s.check_indexes().unwrap();
                (s, graph)
            };
            let (warm, graph) = make(Observed, Statistical);
            let (cold, rebuilt) = make(Statistical, Observed);
            let edit = |a, b| {
                let mut g = graph.borrow_mut();
                let ids = g.token_sequence().unwrap();
                for (i, &mode) in [a, b].iter().enumerate().take(sentences) {
                    let sentence = g.sentence_of(ids[5 * i]).unwrap();
                    for id in g
                        .sentence_order(sentence)
                        .unwrap()
                        .into_owned()
                        .into_iter()
                        .chain([sentence])
                    {
                        let mut p = g.provenance(id).unwrap().clone();
                        p.mode = mode;
                        g.set_provenance(id, p).unwrap();
                    }
                }
            };
            let before = bits(warm.next_log_probs());
            let after = bits(cold.next_log_probs());
            assert_eq!(before != after, stale && sentences == 1);
            edit(Statistical, Observed);
            assert_eq!(
                graph
                    .borrow()
                    .first_difference(&rebuilt.borrow(), &|_| false),
                None
            );
            let mismatch = stale.then_some(IndexMismatch::Memory);
            assert_eq!(warm.check_indexes().err(), mismatch);
            assert_eq!(warm.first_store_difference(&cold), mismatch);
            edit(Observed, Statistical);
            warm.check_indexes().unwrap();
            assert_eq!(bits(warm.next_log_probs()), before);
        }
    }
}

#[test]
fn filter_rows_depend_on_the_directed_prefix_even_when_words_match() {
    use qlm_block::state::sequence::PRECEDES;
    for kind in [RoleKind::Static, RoleKind::Attended, RoleKind::Occurrence] {
        let m = common::roles::with_roles(false, &[kind], 21);
        let graph = new_graph(budgets(LIMITS.max_tokens, row_width(&m)));
        let mut s = StorySession::on_graph(&m, Policy::Threshold, LIMITS, graph.clone()).unwrap();
        for token in [3, 8, 1, 2, 5, 7, 3] {
            s.push_unscored_from(token, Observed).unwrap();
        }
        let score = bits(s.next_log_probs());
        s.check_indexes().unwrap();
        let ids = graph.borrow().token_sequence().unwrap();
        let reorder = |order: &[NodeId]| {
            let mut g = graph.borrow_mut();
            let next = g.types.get(PRECEDES).unwrap();
            for &n in &ids {
                g.remove_edges(n, next).unwrap();
            }
            for pair in order.windows(2).rev() {
                g.add_edge(pair[0], next, pair[1], 1.).unwrap();
            }
            assert_eq!(g.token_sequence().unwrap(), order);
        };
        let mut swapped = ids.clone();
        swapped.swap(0, 6);
        reorder(&swapped);
        let mismatch = s.check_indexes().err();
        assert_eq!(
            mismatch.as_ref().map(IndexMismatch::store),
            (kind == RoleKind::Occurrence).then_some("role_filter")
        );
        if kind == RoleKind::Occurrence {
            assert_eq!(mismatch, Some(IndexMismatch::RoleFilter { node: ids[6] }));
        }
        reorder(&ids);
        s.check_indexes().unwrap();
        assert_eq!(bits(s.next_log_probs()), score);
        s.push_unscored_from(m.end(), Observed).unwrap();
        s.push_unscored_from(3, Observed).unwrap();
        s.check_indexes().unwrap();
    }
}
