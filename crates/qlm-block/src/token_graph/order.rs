//! Prove when the graph's token index is also its directed order.
//! Start with an empty private graph. Only the checked append can change
//! its sequence. Verify the new membership and the one new adjacency
//! before extending the proof. Other graphs always traverse their edges.
//! A writable handle may outlive this read, so issuing one revokes the
//! proof permanently. We never certify a chain from node IDs alone.
use super::{Graph, NodeId, StateError, TokenGraph};

impl TokenGraph {
    // A read from another graph cannot use this proof, even on clones.
    pub(super) fn order<'g>(
        &self,
        g: &'g Graph,
    ) -> Result<std::borrow::Cow<'g, [NodeId]>, StateError> {
        if self.private_order.get()
            && std::ptr::eq(g, self.graph.as_ptr())
            && g.token_nodes().len() == self.tokens
        {
            return Ok(std::borrow::Cow::Borrowed(
                &g.token_nodes()[self.tokens - self.len..],
            ));
        }
        g.sentence_order(self.sentence).map(std::borrow::Cow::Owned)
    }

    pub(crate) fn private_prefix(&self, len: usize) -> bool {
        self.private_order.get() && self.len == len
    }

    // Extend only from the verified tail of this graph, after the
    // actual writer installed membership and directed adjacency.
    pub(super) fn follows(&self, g: &Graph, n: NodeId, previous: Option<NodeId>) -> bool {
        let ids = g.token_nodes();
        if ids.len() != self.tokens + 1
            || ids.last() != Some(&n)
            || g.current() != Some(n)
            || g.sentence_of(n) != Ok(self.sentence)
        {
            return false;
        }
        let Some(rel) = g.types.get(qlm_wgraph::sequence::PRECEDES) else {
            return previous.is_none();
        };
        if g.relation_edges(n, rel).len() != 0 {
            return false;
        }
        let incoming = g.incoming_sources(n, rel);
        match previous {
            None => self.tokens == 0 && incoming.len() == 0,
            Some(p) => {
                self.tokens != 0
                    && ids[self.tokens - 1] == p
                    && incoming.eq([p])
                    && g.relation_edges(p, rel).map(|e| e.dst).eq([n])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        bench_data::{model, Sizes},
        Policy, Session,
    };
    use qlm_wgraph::sequence::{IN_SENTENCE, PRECEDES};
    use std::borrow::Cow;

    #[test]
    fn order_borrows_only_its_own_verified_chain() {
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
        let never = tg.graph();
        drop(never);
        assert!(matches!(tg.order(&tg.graph_ref()).unwrap(), Cow::Owned(_)));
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
    fn private_prefix_and_ordinary_walk_agree_through_end_and_limit() {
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
            assert!(tg.private_prefix(tg.len()));
            assert!(!b.token_graph().unwrap().private_prefix(tg.len()));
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
}
