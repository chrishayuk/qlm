use super::*;
use qlm_block::story::IndexMismatch;
use qlm_block::token_graph::{budgets, model_graph, row_width};

/// Two sentences with the same words can exchange admission without changing any counts.
/// Use a retained handle to simulate a stale cache, never as a supported session edit.
#[test]
fn memory_checks_its_sources_against_current_sentence_origins() {
    let m = model();
    let observed = || rules(&[(Observed, Admit::All)]);
    for sentences in [1, 2] {
        for (policy, stale) in [
            (None, false),
            (Some(StoryAdmission { memory: observed() }), true),
            (
                Some(StoryAdmission {
                    memory: rules(&[(Observed, Admit::All), (Statistical, Admit::Last(1))]),
                }),
                false,
            ),
        ] {
            let make = |a, b| {
                let graph = model_graph(&m, budgets(LIMITS.max_tokens, row_width(&m)));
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
            assert_eq!(
                before,
                bits(cold.next_log_probs()),
                "no reader of the memory predicts"
            );
            let differs = warm.memory_state() != cold.memory_state();
            assert_eq!(differs, stale && sentences == 1);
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
