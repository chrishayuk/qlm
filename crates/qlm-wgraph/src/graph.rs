//! The working graph of one story: its Token occurrences and the typed state written around them.

use crate::basics::{NodeId, Token};
use crate::{Node, Types};

/// The working graph of one story prefix, built Token by Token.
#[derive(Clone, Default)]
pub struct Graph {
    pub types: Types,
    pub(crate) nodes: Vec<Node>,
    /// The Token nodes in text order.
    pub(crate) token_nodes: Vec<NodeId>,
    pub(crate) state: crate::state::State,
}

impl Graph {
    /// An empty graph. Typed writes need budgets first ([`Graph::set_state_budgets`]).
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Whether any typed edge leaves or reaches node `n` (something on the graph was written from it or refers to it).
    pub fn is_referenced(&self, n: NodeId) -> bool {
        !self.out_edges(n).is_empty()
            || (self.state.links.incoming(n)).is_some_and(|sources| !sources.is_empty())
    }

    /// The word of the Token that follows node `n` (`None` for the last Token, a typed node, or an id not in the
    /// graph).
    pub fn successor(&self, n: NodeId) -> Option<Token> {
        self.token(n)?;
        // Token ids rise in text order. Typed nodes may lie between two of them.
        let after = self.token_nodes.partition_point(|&t| t <= n);
        self.token(*self.token_nodes.get(after)?)
    }

    /// Append the next Token as a new node.
    /// Panics while a region is open (`crate::region`): a region holds typed nodes only.
    pub fn add(&mut self, tok: Token) {
        assert!(
            self.state.regions.is_empty(),
            "a token added while a working-graph region is open"
        );
        self.token_nodes.push(self.nodes.len());
        self.mark_write();
        self.nodes.push(Node {
            word: Some(tok),
            ..Node::default()
        });
        self.state.links.add();
        self.state.attrs.add();
    }

    /// The Token nodes in the order they were added: a Token's ordinal here is its position in the stream,
    /// whatever typed nodes lie between Tokens.
    pub fn token_nodes(&self) -> &[NodeId] {
        &self.token_nodes
    }

    /// The current position (the last Token node), if any Token was added.
    pub fn current(&self) -> Option<NodeId> {
        self.token_nodes.last().copied()
    }

    /// The word of Token node `n`; `None` for a typed node or an id not in the graph.
    pub fn token(&self, n: NodeId) -> Option<Token> {
        self.nodes.get(n)?.word
    }
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("nodes", &self.nodes.len())
            .finish_non_exhaustive()
    }
}
