//! A sentence's directed Token order and the checks of what is stored along it.
use super::{Graph, NodeId, StateError, TokenGraph};
use std::borrow::Cow;

impl TokenGraph {
    /// The current sentence's Tokens in their directed order, on this graph or a copy of it.
    pub(super) fn order<'g>(&self, g: &'g Graph) -> Result<Cow<'g, [NodeId]>, StateError> {
        g.sentence_order(self.sentence)
    }

    /// Audit stored occurrence filters against the directed, vocabulary-checked
    /// story. The same word at another position can have a different posterior.
    pub(crate) fn stale_role_row(
        &self,
        m: &crate::Model,
        g: &Graph,
        order: &[NodeId],
    ) -> Option<NodeId> {
        if self.rows.roles.iter().all(Option::is_none) {
            return None;
        }
        let mut filters = m.role_filters();
        for &node in order {
            let tok = g.token(node).expect("checked story token") as usize;
            if tok == m.end() {
                // END closes the sentence without storing a filter row.
                filters = m.role_filters();
                continue;
            }
            if !m.roles_read(&filters, tok) {
                return Some(node);
            }
            m.advance_roles(&mut filters, tok);
            for (f, t) in filters.iter().zip(&self.rows.roles) {
                if let Some(t) = t {
                    let Some(actual) = g.dense(node, *t) else {
                        return Some(node);
                    };
                    if !actual
                        .iter()
                        .copied()
                        .map(f64::to_bits)
                        .eq(f.to_row().into_iter().map(f64::to_bits))
                    {
                        return Some(node);
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::sequence::{IN_SENTENCE, PRECEDES};
    use crate::{
        bench_data::{model, Sizes},
        Policy, Session,
    };

    #[test]
    fn order_borrows_only_a_known_chain() {
        let m = model(Sizes::SMALL, false, 21);
        let mut tg = TokenGraph::new(&m, 6).unwrap();
        let mut ids = vec![];
        for t in [3, 3, 8, 2, 5] {
            ids.push(tg.push(&m, t).unwrap());
            let g = tg.graph_ref();
            let order = tg.order(&g).unwrap();
            assert!(matches!(order, Cow::Borrowed(_)));
            assert_eq!(&*order, ids);
            assert_eq!(order, g.sentence_order(tg.sentence()).unwrap());
        }
        let mut foreign = tg.graph_ref().clone();
        let next = foreign.types.get(PRECEDES).unwrap();
        for &n in &ids {
            foreign.remove_edges(n, next).unwrap();
        }
        ids.swap(1, 2);
        for pair in ids.windows(2).rev() {
            foreign.add_edge(pair[0], next, pair[1], 1.).unwrap();
        }
        assert_eq!(tg.node_at(&foreign, 1).unwrap(), ids[1]);
        assert_ne!(tg.node_at(&tg.graph_ref(), 1).unwrap(), ids[1]);
        assert!(matches!(tg.order(&foreign).unwrap(), Cow::Owned(_)));
        let handle = tg.graph();
        let mut g = handle.borrow_mut();
        let member = g.types.get(IN_SENTENCE).unwrap();
        g.remove_edges(ids[4], member).unwrap();
        drop(g);
        assert!(tg.validate_sequence().is_err());
        assert!(tg.push(&m, 3).is_err());
        assert_eq!(tg.len(), 5);
    }

    #[test]
    fn a_shared_handle_changes_nothing_through_end_and_limit() {
        let m = model(Sizes::SMALL, false, 21);
        let mut a = Session::new(&m, Policy::Threshold, 8).unwrap();
        let mut b = Session::new(&m, Policy::Threshold, 8).unwrap();
        let handle = b.token_graph().unwrap().graph();
        for token in [1, 1, 3, 4, 1, 3, 4, m.end()] {
            assert_eq!(a.next_logits(), b.next_logits());
            assert_eq!(
                a.try_push(token).unwrap().to_bits(),
                b.try_push(token).unwrap().to_bits()
            );
            let tg = a.token_graph().unwrap();
            assert_eq!(
                tg.graph_ref()
                    .first_difference(&handle.borrow(), &|_| false),
                None
            );
        }
        let before = a.next_logits();
        assert_eq!(a.try_push(1), Err(StateError::Budget("max_tokens")));
        assert_eq!(before, a.next_logits());
        assert_eq!(before, b.next_logits());
        let mut graph = a.into_token_graph().unwrap();
        graph.begin_sentence(&m).unwrap();
        assert!(graph.order(&graph.graph_ref()).unwrap().is_empty());
    }

    #[test]
    fn words_and_dense_reads_follow_the_same_edited_occurrences() {
        let m = model(Sizes::SMALL, false, 21);
        let mut session = Session::new(&m, Policy::Threshold, 5).unwrap();
        for token in [3, 3, 8, 2, 5] {
            session.try_push_unscored(token).unwrap();
        }
        let tg = session.token_graph().unwrap();
        let handle = tg.graph();
        let ids = handle.borrow().token_nodes().to_vec();
        let route = vec![crate::Slot {
            node: 1,
            weight: 1.0,
        }];
        let observe = || {
            let words = session.with_reads(|reads| {
                assert_eq!(reads.word(crate::START_NODE, m.start()), m.start());
                (0..reads.len())
                    .map(|pos| reads.word(pos, m.start()))
                    .collect::<Vec<_>>()
            });
            assert_eq!(session.tokens(), words);
            let feature = session.position(&route, false, None);
            (
                words,
                feature.read,
                tg.node_at(&handle.borrow(), 1).unwrap(),
            )
        };
        let reorder = |order: &[usize]| {
            let mut g = handle.borrow_mut();
            let next = g.types.get(PRECEDES).unwrap();
            for &id in &ids {
                g.remove_edges(id, next).unwrap();
            }
            for pair in order.windows(2).rev() {
                g.add_edge(ids[pair[0]], next, ids[pair[1]], 1.).unwrap();
            }
        };
        let before = observe();
        assert_eq!(before.0, [3, 3, 8, 2, 5]);
        assert_eq!(before.2, ids[1]);
        reorder(&[1, 0, 2, 3, 4]);
        let equal = observe();
        assert_eq!(before.0, equal.0);
        assert_eq!(before.1, equal.1);
        assert_eq!(equal.2, ids[0]);
        reorder(&[0, 2, 1, 3, 4]);
        let changed = observe();
        assert_eq!(changed.0, [3, 8, 3, 2, 5]);
        assert_ne!(before.1, changed.1);
        assert_eq!(changed.2, ids[2]);
        reorder(&[0, 1, 2, 3, 4]);
        assert_eq!(before, observe());
    }
}
