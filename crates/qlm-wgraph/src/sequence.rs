//! Directed occurrence order. Allocation order and edge insertion order carry no meaning.
use crate::basics::NodeId;
use crate::{Graph, NodeKind, StateError};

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
        let mut members = node.edges.iter().filter(|e| e.rel == rel);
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
        mut visit: impl FnMut(NodeId),
    ) -> Result<(), StateError> {
        let bad = StateError::Malformed("expected one linear Token sequence");
        if members.is_empty() {
            return Ok(());
        }
        let rel = self.types.get(PRECEDES);
        let inside = |n| -> Result<bool, StateError> {
            if self.kind(n) != Some(NodeKind::Token) {
                return Err(bad.clone());
            }
            match sentence {
                Some(s) => Ok(self.sentence_of(n)? == s),
                None => Ok(true),
            }
        };
        let mut head = None;
        for &n in members {
            if !inside(n)? {
                return Err(bad.clone());
            }
            let mut incoming = rel.into_iter().flat_map(|r| self.incoming_sources(n, r));
            let starts = match incoming.next() {
                None => true,
                Some(p) => !inside(p)?,
            };
            if incoming.next().is_some() || (starts && head.replace(n).is_some()) {
                return Err(bad);
            }
        }
        let mut visited = 0;
        while let Some(n) = head {
            if visited == members.len() {
                return Err(bad);
            }
            visit(n);
            visited += 1;
            let mut edges = self.nodes[n].edges.iter().filter(|e| Some(e.rel) == rel);
            head = match edges.next() {
                Some(e) if inside(e.dst)? => Some(e.dst),
                _ => None,
            };
            if edges.next().is_some() {
                return Err(bad);
            }
        }
        if visited != members.len() {
            return Err(bad);
        }
        Ok(())
    }
}
