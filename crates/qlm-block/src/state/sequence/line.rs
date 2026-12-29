//! How far the Token index is known to be the directed Token order.
//!
//! The order comes from the links alone. [`Line`] only remembers that they were read: the first `ordered` Tokens of the
//! index follow one another by exactly one link each way, and the first `housed` have exactly one Sentence each. Every
//! edge write passes through [`Graph::changed_line`], which takes back what the write touched and then extends from
//! there, so appending a Token costs its own two links and a read of an unedited document walks nothing. A reader that
//! finds the marks short walks the links, which alone decide the order or the refusal.
use super::{IN_SENTENCE, PRECEDES};
use crate::state::{Graph, NodeKind, StateError};
use crate::state::{NodeId, TypeId};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::state) struct Line {
    /// The relation ids the marks were made with, from the first such edge on.
    precedes: Option<TypeId>,
    member: Option<TypeId>,
    ordered: usize,
    housed: usize,
}

impl Graph {
    /// Take back what an edge `src --rel--> dst`, written or removed, may have changed, and extend the marks again.
    pub(in crate::state) fn changed_line(&mut self, src: NodeId, rel: TypeId, dst: NodeId) {
        let name = match usize::from(rel) < self.types.len() {
            true => self.types.name(rel),
            false => "",
        };
        let (orders, houses) = (name == PRECEDES, name == IN_SENTENCE);
        let mut line = self.state.line;
        // The first edge of its relation, or a type table that gives the id another meaning.
        if orders != (line.precedes == Some(rel)) {
            (line.precedes, line.ordered) = (orders.then_some(rel), 0);
        }
        if houses != (line.member == Some(rel)) {
            (line.member, line.housed) = (houses.then_some(rel), 0);
        }
        let place = |n: NodeId| self.token_nodes.binary_search(&n);
        if orders {
            // the link out of the last ordered Token is not part of the mark
            if let Ok(i) = place(src) {
                line.ordered = line.ordered.min(i + 1);
            }
            if let Ok(i) = place(dst) {
                line.ordered = line.ordered.min(i);
            }
            while line.ordered < self.token_nodes.len() && self.is_linked(rel, line.ordered) {
                line.ordered += 1;
            }
        }
        if houses {
            if let Ok(i) = place(src) {
                line.housed = line.housed.min(i);
            }
            while (self.token_nodes.get(line.housed))
                .is_some_and(|&n| self.single_sentence(n, rel).is_some())
            {
                line.housed += 1;
            }
        }
        self.state.line = line;
    }

    /// Whether the `i`th Token of the index is linked to the one before it, and to nothing else on that side. The first
    /// has nothing before it.
    fn is_linked(&self, precedes: TypeId, i: usize) -> bool {
        let n = self.token_nodes[i];
        let before = self.incoming_sources(n, precedes);
        match i.checked_sub(1).map(|i| self.token_nodes[i]) {
            None => before.len() == 0,
            Some(p) => before.eq([p]) && self.relation_edges(p, precedes).map(|e| e.dst).eq([n]),
        }
    }

    /// The one Sentence of a Token by its only membership edge.
    pub(super) fn single_sentence(&self, token: NodeId, member: TypeId) -> Option<NodeId> {
        let mut edges = self.relation_edges(token, member);
        let sentence = edges.next()?.dst;
        (edges.next().is_none()
            && self.kind(token) == Some(NodeKind::Token)
            && self.kind(sentence) == Some(NodeKind::Sentence))
        .then_some(sentence)
    }

    /// The Token index, where the marks show that it is the directed order.
    pub(super) fn known_order(&self) -> Option<&[NodeId]> {
        let (line, &last) = (&self.state.line, self.token_nodes.last()?);
        let precedes = self.types.get(PRECEDES);
        // one Token has no link to mark: it is the order if nothing links to it or from it
        let marked = match (self.token_nodes.len(), precedes) {
            (1, None) => true,
            (1, Some(r)) => self.is_linked(r, 0),
            (n, _) => line.ordered == n && line.precedes.is_some() && line.precedes == precedes,
        };
        let known = marked && precedes.is_none_or(|r| self.relation_edges(last, r).len() == 0);
        debug_assert!(
            !known || self.walked().as_ref() == Ok(&self.token_nodes),
            "the marks differ from the links"
        );
        known.then_some(&self.token_nodes)
    }

    /// The order by the links alone.
    pub(super) fn walked(&self) -> Result<Vec<NodeId>, StateError> {
        let mut order = Vec::with_capacity(self.token_nodes.len());
        self.ordered(&self.token_nodes, None, |n| order.push(n))?;
        Ok(order)
    }

    /// The Tokens of `sentence` as the part of a known order that they fill. None where the marks do not show it.
    pub(super) fn known_members(&self, sentence: NodeId) -> Option<&[NodeId]> {
        let order = self.known_order()?;
        let member = self.state.line.member?;
        if !self.has_known_sentences() {
            return None;
        }
        let mut members = self.incoming_sources(sentence, member);
        let start = order.binary_search(&members.next()?).ok()?;
        let part = order.get(start..=start + members.len())?;
        part[1..].iter().copied().eq(members).then_some(part)
    }

    /// Whether every Token is known to have exactly one Sentence.
    pub(super) fn has_known_sentences(&self) -> bool {
        let line = &self.state.line;
        line.housed == self.token_nodes.len()
            && (line.member.is_none() || self.types.get(IN_SENTENCE) == line.member)
    }
}

#[cfg(test)]
mod tests;
