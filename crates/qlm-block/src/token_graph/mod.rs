//! **Token prediction over the working graph** (review 2026-12-08, compromise 3).
//!
//! A session on the [`ReadPath::Graph`] path writes every token it takes into a working graph
//! ([`qlm_wgraph::Graph`]) as a Token node, through the graph's own token index ([`Graph::add`]),
//! and the block's attention addresses those nodes through the common [`qlm_wgraph::Address`]
//! contract ([`BlockAttention`]) instead of indexing token arrays.
//!
//! ## What is on the graph
//!
//! - **Token nodes.** One per token taken, in order ([`Graph::add`]: the token index, with its
//!   statistical features). Each carries
//!   - the exact attribute [`POSITION`]: its position in its sentence (0-based);
//!   - the dense row [`KEY`] (width q1): the token's addressing vector, the representation the
//!     block's attention reads as query and key (`eq1`, [`crate::Addressing::vector`]).
//! - **Sentence nodes** ([`NodeKind::Sentence`]). One per sentence, written before its first
//!   token. It carries START's addressing vector as its [`KEY`] row: it is START, the query at a
//!   sentence's first position and the optional START read candidate. A sentence's tokens are the
//!   token nodes after its sentence node.
//! - **Attention scoring and routing.** [`BlockAttention`] scores the sentence's token nodes
//!   (and the self and START candidates) for the query node from their rows and their distances
//!   in the token index; [`crate::Model::route_on_graph`] turns the scores into the route with the
//!   same selection and weighting as the array path.
//!
//! ## What is not on the graph yet
//!
//! - **The read.** The routed slots are mapped back to sentence positions, and the read
//!   (`Σ weight · value(token)`), the transform, the further heads of a two-pass model, the story
//!   read and the readout still run over token arrays (`crate::model::execute`).
//! - The composed session's document graph ([`crate::compose`]) is a separate graph.
//!
//! ## Bounds
//!
//! A token graph holds at most `max_tokens` token nodes (caller-supplied), one sentence node per
//! sentence (at most `max_tokens + 1`), and their rows. A refused write changes nothing.
//!
//! ## Parity
//!
//! The scores are computed by the same arithmetic as the array path ([`crate::Addressing::query`],
//! [`crate::Addressing::key_score`], [`crate::Addressing::pair_score`]) on the same vectors, so the
//! routes, reads and logits of the two paths are equal bit for bit (`tests/token_graph.rs`).

mod attention;

pub use attention::BlockAttention;

use crate::model::Model;
use qlm_alu::Value as Exact;
use qlm_wgraph::basics::{NodeId, Token, TypeId};
use qlm_wgraph::{
    Graph, Mode, NodeKind, Predict, Provenance, SharedGraph, StateBudgets, StateError,
};
use std::cell::RefCell;
use std::rc::Rc;

/// The dense type of the addressing vectors on token and sentence nodes.
pub const KEY: &str = "block.address";
/// The exact attribute holding a token node's position in its sentence.
pub const POSITION: &str = "block.position";

/// Where a session's attention is addressed: over token arrays (the parity reference) or over
/// Token nodes of a working graph, which holds at most `max_tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadPath {
    Array,
    Graph { max_tokens: usize },
}

/// The working graph of one session's tokens (see the module).
pub struct TokenGraph {
    graph: SharedGraph,
    key: TypeId,
    position: TypeId,
    width: usize,
    max_tokens: usize,
    /// The current sentence's node.
    sentence: NodeId,
    /// Tokens in the current sentence.
    len: usize,
}

impl std::fmt::Debug for TokenGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenGraph")
            .field("sentence", &self.sentence)
            .field("len", &self.len)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

/// The typed-state budgets of a token graph of `max_tokens` tokens with rows of `width`: one
/// sentence node per token and one more, and a row on every node.
pub fn budgets(max_tokens: usize, width: usize) -> StateBudgets {
    let nodes = max_tokens.saturating_add(1);
    StateBudgets {
        max_nodes: nodes,
        max_edges: 0,
        max_dense_values: nodes.saturating_add(max_tokens).saturating_mul(width),
    }
}

impl TokenGraph {
    /// An empty token graph for `m`'s tokens, holding at most `max_tokens` tokens, with its first
    /// sentence begun.
    pub fn new(m: &Model, max_tokens: usize) -> Result<Self, StateError> {
        let width = m.address.q1;
        // the graph's end token is the model's END, so the token index's sentence features agree
        let mut g = Graph::new(&[], vec![], vec![], m.end() as Token, true, Predict::Final);
        g.set_state_budgets(budgets(max_tokens, width));
        let graph: SharedGraph = Rc::new(RefCell::new(g));
        let (key, position) = {
            let mut g = graph.borrow_mut();
            (g.declare_dense(KEY, width)?, g.types.id(POSITION))
        };
        let mut tg = TokenGraph {
            graph,
            key,
            position,
            width,
            max_tokens,
            sentence: 0,
            len: 0,
        };
        tg.begin_sentence(m)?;
        Ok(tg)
    }

    /// The working graph (shared handle).
    pub fn graph(&self) -> SharedGraph {
        self.graph.clone()
    }
    /// The dense type of the addressing rows ([`KEY`]).
    pub fn key(&self) -> TypeId {
        self.key
    }
    /// The position attribute's type ([`POSITION`]).
    pub fn position_type(&self) -> TypeId {
        self.position
    }
    /// The current sentence's node.
    pub fn sentence(&self) -> NodeId {
        self.sentence
    }
    /// Tokens in the current sentence.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The token budget.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// The query node of the next position: the current sentence's last token node, or the
    /// sentence node (START) before its first token.
    pub fn query(&self) -> NodeId {
        if self.len == 0 {
            self.sentence
        } else {
            *self.graph.borrow().token_nodes().last().expect("a token")
        }
    }

    /// The sentence position of a node addressed by [`BlockAttention`] in the current sentence:
    /// a token node's position, or [`crate::START_NODE`] for the sentence node.
    pub fn position_of(&self, g: &Graph, n: NodeId) -> usize {
        if n == self.sentence {
            return crate::START_NODE;
        }
        let toks = g.token_nodes();
        let first = toks.partition_point(|&x| x < self.sentence);
        let o = toks.partition_point(|&x| x < n);
        debug_assert_eq!(toks.get(o), Some(&n), "a token node");
        o - first
    }

    /// Whether one more token fits, without writing anything.
    pub fn check_token(&self) -> Result<(), StateError> {
        let g = self.graph.borrow();
        if g.token_nodes().len() >= self.max_tokens {
            return Err(StateError::Budget("max_tokens"));
        }
        self.check_row(&g)
    }

    fn check_row(&self, g: &Graph) -> Result<(), StateError> {
        let b = g.scope_budgets()?;
        if g.dense_values().saturating_add(self.width) > b.max_dense_values {
            return Err(StateError::Budget("max_dense_values"));
        }
        Ok(())
    }

    /// Begins a sentence: a Sentence node carrying START's addressing vector. Refused (nothing
    /// written) beyond the budgets.
    pub fn begin_sentence(&mut self, m: &Model) -> Result<NodeId, StateError> {
        let mut g = self.graph.borrow_mut();
        g.room_for(1, &[])?;
        self.check_row(&g)?;
        let n = g.add_node(
            NodeKind::Sentence,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "block.sentence".into(),
            },
        )?;
        g.set_dense(n, self.key, m.address.vector(m.start()))
            .expect("room checked");
        self.sentence = n;
        self.len = 0;
        Ok(n)
    }

    /// Writes token `tok` as the next Token node of the current sentence, with its position and
    /// its addressing row. Refused (nothing written) beyond the token or dense budgets.
    pub fn push(&mut self, m: &Model, tok: usize) -> Result<NodeId, StateError> {
        self.check_token()?;
        let mut g = self.graph.borrow_mut();
        g.add(tok as Token);
        let n = *g.token_nodes().last().expect("just added");
        g.set_dense(n, self.key, m.address.vector(tok))
            .expect("room checked");
        g.set_attr(n, self.position, Exact::int(self.len as u64))
            .expect("a token node outside any region");
        self.len += 1;
        Ok(n)
    }
}
