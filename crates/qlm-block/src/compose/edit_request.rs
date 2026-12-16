//! The one generic graph-edit entry point, [`ComposedSession::apply_graph_edit`]: a typed request
//! ([`GraphEditRequest`]) applied through the session's logged edit route ([`super::graph_edit`]: checked whole before
//! anything is written, logged under the record's interventions with Mode::Intervention provenance, the edited node
//! marked, the session's caches at the position dropped), refused with a typed [`GraphEditError`] that leaves the
//! graph, the caches and the edit log as they were.
//!
//! A Token edit ([`GraphEditRequest::TokenSet`]) is the first request through it. It is a test enabler: it adds no
//! path to prediction (prediction reads the Token nodes as it always has). The mention and slot edits move onto this
//! entry point on 17 Dec 2026 and their own methods are then deleted (set_mention_value, repoint_mention, set_slot,
//! move_slot, clear_slot); their refusals become variants of [`GraphEditError`] then.
//!
//! What a Token edit does NOT change, deliberately: the story's own copies of its tokens (StoryState's counts and
//! kept sentences, the story-memory decay's token copy, which re-syncs on node ids and not on token values, the exact
//! memory). Those are the stores whose authority the StoryState intervention measures; the migration to an index
//! rebuilt from the Token nodes is its own change.
use super::graph_edit::{EditFailure, GraphEdit};
use super::numeric_step::MentionTypes;
use qlm_wgraph::basics::{NodeId, Token};
use qlm_wgraph::{Graph, RetokenError};

/// A graph edit, as a caller asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphEditRequest {
    /// Token node `node`, of a completed sentence, takes word `token` (a word of the base vocabulary).
    TokenSet { node: NodeId, token: u32 },
}

/// Why a graph edit was refused. Nothing was changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphEditError {
    /// The node is not a Token node.
    NotAToken(NodeId),
    /// The Token is in the open sentence (a Token edit is of a completed sentence only).
    OpenSentence { node: NodeId },
    /// END on either side: it closes a sentence, so the edit would change the sentence structure.
    End,
    /// The open vocabulary's stand-in for a spelled word, on either side (the word's spelling is document state the
    /// edit would leave behind).
    SpelledWord { token: u32 },
    /// A token outside the base vocabulary.
    OutsideVocabulary { token: u32 },
    /// The Token mentions a quantity (its value is the mention's: edit the mention instead).
    MentionsQuantity { node: NodeId },
    /// A region is open on the graph.
    RegionOpen,
    /// The session refused before the edit was checked (after a failed push, during a push or a read, a graph
    /// without budgets, no token graph). Text until 17 Dec 2026, when the session refusals become typed variants
    /// with the mention and slot edits' (NEW_NODE_IN_REGION).
    Session(String),
}

impl std::fmt::Display for GraphEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphEditError::NotAToken(n) => write!(f, "node {n} is not a Token node"),
            GraphEditError::OpenSentence { node } => {
                write!(f, "Token {node} is in the open sentence: only a completed sentence's Tokens are edited")
            }
            GraphEditError::End => {
                f.write_str("END closes a sentence: a Token edit cannot write or replace it")
            }
            GraphEditError::SpelledWord { token } => {
                write!(
                    f,
                    "token {token} stands for a spelled word: its spelling is not a Token edit's"
                )
            }
            GraphEditError::OutsideVocabulary { token } => {
                write!(f, "token {token} is not a word of the base vocabulary")
            }
            GraphEditError::MentionsQuantity { node } => {
                write!(
                    f,
                    "Token {node} mentions a quantity: edit the mention's value instead"
                )
            }
            GraphEditError::RegionOpen => f.write_str("a Token edit while a region is open"),
            GraphEditError::Session(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GraphEditError {}

/// What a Token edit is checked against: the end token, the open vocabulary's stand-in for a spelled word (none
/// without one), and the open sentence's node (Tokens after it are the open sentence's).
#[derive(Clone, Copy, Debug)]
pub struct TokenBounds {
    pub end: u32,
    pub spelled: Option<u32>,
    pub open_from: NodeId,
}

impl TokenBounds {
    /// `token` as a word a Token edit may write or replace.
    fn word(&self, token: u32) -> Result<(), GraphEditError> {
        if token == self.end {
            return Err(GraphEditError::End);
        }
        if token > self.end {
            return Err(GraphEditError::OutsideVocabulary { token });
        }
        if Some(token) == self.spelled {
            return Err(GraphEditError::SpelledWord { token });
        }
        Ok(())
    }
}

/// Token node `node` takes word `token`, checked whole first ([`Graph::retoken`] changes nothing on a refusal).
pub fn token_set(
    g: &mut Graph,
    bounds: TokenBounds,
    node: NodeId,
    token: u32,
) -> Result<GraphEdit, GraphEditError> {
    bounds.word(token)?;
    let is_token = g.token_nodes().binary_search(&node).is_ok();
    let old = (g.token(node).filter(|_| is_token)).ok_or(GraphEditError::NotAToken(node))?;
    let old = u32::try_from(old).map_err(|_| GraphEditError::NotAToken(node))?;
    bounds.word(old)?;
    if node >= bounds.open_from {
        return Err(GraphEditError::OpenSentence { node });
    }
    if let Some(m) = MentionTypes::lookup(g) {
        if g.out_edges(node).iter().any(|e| e.rel == m.mentions) {
            return Err(GraphEditError::MentionsQuantity { node });
        }
    }
    g.retoken(node, Token::from(token)).map_err(|e| match e {
        RetokenError::NotAToken(n) => GraphEditError::NotAToken(n),
        RetokenError::End => GraphEditError::End,
        RetokenError::RegionOpen => GraphEditError::RegionOpen,
    })?;
    Ok(GraphEdit::TokenSet {
        node,
        old,
        new: token,
    })
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Applies graph edit `edit` through the logged edit route; refused, typed, with nothing changed.
    pub fn apply_graph_edit(&mut self, edit: GraphEditRequest) -> Result<(), GraphEditError> {
        match edit {
            GraphEditRequest::TokenSet { node, token } => {
                let bounds = (self.token_edit_bounds()).ok_or_else(|| {
                    GraphEditError::Session("a Token edit needs the token graph".into())
                })?;
                let mut typed = None;
                let out = self.edit_graph(|g| {
                    token_set(g, bounds, node, token).map_err(|e| {
                        let f = EditFailure::from(e.to_string());
                        typed = Some(e);
                        f
                    })
                });
                match out {
                    // the base session's distribution and the numeric step's word index are copies of the words
                    Ok(()) => {
                        self.forget_token_copies();
                        Ok(())
                    }
                    Err(m) => Err(typed.unwrap_or(GraphEditError::Session(m))),
                }
            }
        }
    }
}
