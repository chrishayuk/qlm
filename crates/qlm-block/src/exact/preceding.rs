//! The Tokens before a position, as an address.

use crate::reads::{Address, Scores};
use crate::state::{Graph, NodeId, NodeKind, StateError};

/// The Tokens before the query, nearest first, at most `most` of them. A score is minus the number of Tokens between.
/// A Token stands after its own predecessors. A Result is a pending prediction's position, after the document's last
/// Token. No other kind of node has a place in the text, so any other is refused.
#[derive(Clone, Copy, Debug)]
pub struct Preceding {
    pub most: usize,
}
impl Address for Preceding {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, StateError> {
        if self.most == 0 {
            return Ok(Vec::new());
        }
        let tokens = g.token_sequence()?;
        let before = match g.kind(from).ok_or(StateError::NoNode(from))? {
            NodeKind::Token => (tokens.iter().position(|&t| t == from))
                .ok_or(StateError::Malformed("expected Token query"))?,
            NodeKind::Result => tokens.len(),
            _ => return Err(StateError::Malformed("expected Token or Result query")),
        };
        let nearest = tokens[..before].iter().rev().take(self.most);
        Ok(nearest
            .enumerate()
            .map(|(between, &n)| (n, 0.0 - between as f64))
            .collect())
    }
}
