//! Directed occurrence order. Allocation order and edge insertion order carry no meaning.
use crate::basics::{NodeId, TypeId};
use crate::{Graph, NodeKind, StateError};
use knotrail::chain::{self, Broken, Links};

/// One outgoing edge per non-final Token, across sentence boundaries.
pub const PRECEDES: &str = "sequence.precedes";
/// Each document Token belongs to exactly one Sentence, including END.
pub const IN_SENTENCE: &str = "sequence.in_sentence";

impl Graph {
    /// The sentence that owns this Token. A missing or ambiguous binding is malformed.
    pub fn sentence_of(&self, token: NodeId) -> Result<NodeId, StateError> {
        let bad = StateError::Malformed("expected a single Token to Sentence membership");
        let rel = self.types.get(IN_SENTENCE).ok_or(bad.clone())?;
        let node = self.nodes.get(token).ok_or(StateError::NoNode(token))?;
        let mut members = self.relation_edges(token, rel);
        let first = members.next().ok_or(bad.clone())?;
        if node.kind != NodeKind::Token
            || self.kind(first.dst) != Some(NodeKind::Sentence)
            || members.next().is_some()
        {
            return Err(bad);
        }
        Ok(first.dst)
    }

    /// Read a sentence by its membership edges. Follow its part of the document
    /// chain exactly once. A disconnected, cyclic or branching chain is refused.
    pub fn sentence_order(&self, sentence: NodeId) -> Result<Vec<NodeId>, StateError> {
        if self.kind(sentence) != Some(NodeKind::Sentence) {
            return Err(StateError::Malformed("expected Sentence"));
        }
        let Some(rel) = self.types.get(IN_SENTENCE) else {
            return Ok(Vec::new());
        };
        let members = self.incoming(sentence, rel);
        let mut out = Vec::with_capacity(members.len());
        self.ordered(&members, Some(sentence), |n| out.push(n))?;
        Ok(out)
    }

    /// All Token occurrences in directed order. The token index provides the
    /// population only. No position or successor is inferred from it.
    pub fn token_sequence(&self) -> Result<Vec<NodeId>, StateError> {
        let mut out = Vec::with_capacity(self.token_nodes().len());
        self.fold_tokens((), |(), n| out.push(n))?;
        Ok(out)
    }

    /// Reduce the directed Token sequence without retaining a document-sized
    /// vector. The accumulator is returned only for a complete linear chain.
    /// A malformed suffix may discard a visited prefix, so keep effects local.
    pub fn fold_tokens<T>(
        &self,
        mut state: T,
        mut visit: impl FnMut(&mut T, NodeId),
    ) -> Result<T, StateError> {
        self.ordered(self.token_nodes(), None, |n| visit(&mut state, n))?;
        Ok(state)
    }

    fn ordered(
        &self,
        members: &[NodeId],
        sentence: Option<NodeId>,
        visit: impl FnMut(NodeId),
    ) -> Result<(), StateError> {
        if members.is_empty() {
            return Ok(());
        }
        let links = Sequence {
            graph: self,
            sentence,
            precedes: self.types.get(PRECEDES),
        };
        chain::follow(&links, members, visit)
    }
}

// The document token index and the incoming membership index supply the
// population. Only the directed links give its order. A predecessor outside
// the sentence is a boundary, but a non-token is malformed in either scope.
struct Sequence<'a> {
    graph: &'a Graph,
    sentence: Option<NodeId>,
    precedes: Option<TypeId>,
}

impl From<Broken> for StateError {
    fn from(_: Broken) -> Self {
        Self::Malformed("expected one linear Token sequence")
    }
}

impl Links for Sequence<'_> {
    type Node = NodeId;
    type Error = StateError;

    fn before(&self, n: NodeId) -> impl Iterator<Item = NodeId> {
        self.precedes
            .into_iter()
            .flat_map(move |r| self.graph.incoming_sources(n, r))
    }

    fn after(&self, n: NodeId) -> impl Iterator<Item = NodeId> {
        self.precedes
            .into_iter()
            .flat_map(move |r| self.graph.relation_edges(n, r))
            .map(|e| e.dst)
    }

    fn is_inside(&self, n: NodeId) -> Result<bool, StateError> {
        if self.graph.kind(n) != Some(NodeKind::Token) {
            return Err(Broken::Outside.into());
        }
        match self.sentence {
            Some(s) => Ok(self.graph.sentence_of(n)? == s),
            None => Ok(true),
        }
    }
}
