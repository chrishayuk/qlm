//! Directed occurrence order. Allocation order and edge insertion order carry no meaning.
use crate::state::{Graph, NodeKind, StateError};
use crate::state::{NodeId, TypeId};
use knotrail::chain::{self, Broken, Links};
use std::borrow::Cow;

pub(in crate::state) mod line;

/// One outgoing edge per non-final Token, across sentence boundaries.
pub const PRECEDES: &str = "sequence.precedes";
/// Each document Token belongs to exactly one Sentence, including END.
pub const IN_SENTENCE: &str = "sequence.in_sentence";
/// From each Sentence to the one begun after it. The last in this order is the open sentence:
/// the one the pending position is in, which the next Token joins.
pub const NEXT_SENTENCE: &str = "sequence.next_sentence";

impl Graph {
    /// The open sentence: the last Sentence in sentence order ([`NEXT_SENTENCE`]), the one the
    /// pending position is in. None before the first sentence; a broken order (no last Sentence,
    /// or several) is malformed.
    pub fn open_sentence(&self) -> Result<Option<NodeId>, StateError> {
        let sentences = self.nodes_of(NodeKind::Sentence);
        if sentences.is_empty() {
            return Ok(None);
        }
        let next = self.types.get(NEXT_SENTENCE);
        let mut last = sentences
            .into_iter()
            .filter(|&s| next.is_none_or(|r| self.relation_edges(s, r).next().is_none()));
        match (last.next(), last.next()) {
            (Some(s), None) => Ok(Some(s)),
            _ => Err(StateError::Malformed("expected one open sentence")),
        }
    }

    /// Begins a sentence: a Sentence node (provenance `op`), ordered after the open one along
    /// [`NEXT_SENTENCE`], so that it becomes the open sentence. The open sentence is read from the
    /// graph, never kept beside it. Refused (nothing written) beyond the budgets or inside an open
    /// region.
    pub fn begin_sentence(&mut self, op: &str) -> Result<NodeId, StateError> {
        let open = self.room_for_sentence()?;
        let next = (self.types.try_id(NEXT_SENTENCE)).ok_or(StateError::Budget("type names"))?;
        let provenance = crate::state::Provenance {
            mode: crate::state::Mode::Observed,
            by: None,
            op: op.into(),
        };
        let sentence = self.add_node(NodeKind::Sentence, provenance)?;
        if let Some(s) = open {
            self.add_edge(s, next, sentence, 1.0)?;
        }
        Ok(sentence)
    }

    /// Whether a sentence can be begun now, writing nothing: outside any region, with room for its node and for the
    /// order edge out of the open sentence. Returns the open sentence. [`Graph::begin_sentence`] makes this check, and
    /// a caller that must refuse before writing something else first (a sentence's END Token) makes it too.
    pub fn room_for_sentence(&self) -> Result<Option<NodeId>, StateError> {
        if self.open_regions() > 0 {
            return Err(StateError::Malformed(
                "a sentence begun inside an open region",
            ));
        }
        let open = self.open_sentence()?;
        let ordered: Vec<(NodeId, usize)> = open.iter().map(|&s| (s, 1)).collect();
        self.room_for(1, &ordered)?;
        Ok(open)
    }

    /// The sentence that owns this Token. A missing or ambiguous binding is malformed.
    pub fn sentence_of(&self, token: NodeId) -> Result<NodeId, StateError> {
        let bad = StateError::Malformed("expected a single Token to Sentence membership");
        let rel = self.types.get(IN_SENTENCE).ok_or(bad.clone())?;
        if token >= self.len() {
            return Err(StateError::NoNode(token));
        }
        self.single_sentence(token, rel).ok_or(bad)
    }

    /// Whether every Token has its one Sentence ([`Graph::sentence_of`]), or the refusal of the first that has not.
    pub fn check_sentences(&self) -> Result<(), StateError> {
        if self.has_known_sentences() {
            return Ok(());
        }
        (self.token_nodes().iter()).try_for_each(|&n| self.sentence_of(n).map(drop))
    }

    /// Read a sentence by its membership edges. Follow its part of the document
    /// chain exactly once. A disconnected, cyclic or branching chain is refused.
    pub fn sentence_order(&self, sentence: NodeId) -> Result<Cow<'_, [NodeId]>, StateError> {
        if self.kind(sentence) != Some(NodeKind::Sentence) {
            return Err(StateError::Malformed("expected Sentence"));
        }
        let Some(rel) = self.types.get(IN_SENTENCE) else {
            return Ok(Cow::Borrowed(&[]));
        };
        if let Some(known) = self.known_members(sentence) {
            return Ok(Cow::Borrowed(known));
        }
        let members = self.incoming(sentence, rel);
        let mut out = Vec::with_capacity(members.len());
        self.ordered(&members, Some(sentence), |n| out.push(n))?;
        Ok(Cow::Owned(out))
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
        match self.known_order() {
            Some(order) => order.iter().for_each(|&n| visit(&mut state, n)),
            None => self.ordered(self.token_nodes(), None, |n| visit(&mut state, n))?,
        }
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
