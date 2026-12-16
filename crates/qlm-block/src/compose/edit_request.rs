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
//! After a Token edit the story's stores are rebuilt from the Token nodes (`StorySession::reindex`: counts, admitted
//! memory, sentence terms, the open sentence's story-read candidates); the readout rows' decayed-mean sums and the
//! numeric step's word index restart at their next read (the graph's token revision moved). Refused, typed, while
//! a stage keeps rows on Tokens computed from the positions' state ([`GraphEditError::ContextRows`]: the copy read),
//! until those are rebuilt by replay (S1b). Not rebuilt, and never read again for a completed sentence: its later
//! Tokens' first-pass and role rows (read only from the open sentence). Records, not caches: the scored history, the
//! traces, the read log. The exact memory is the composition's tables, not a copy of the document.
use super::graph_edit::{token_held, EditFailure, GraphEdit, OpenRead};
use super::numeric_step::MentionTypes;
use qlm_wgraph::basics::{NodeId, Token, TypeId};
use qlm_wgraph::{Graph, RetokenError, TokenEditCapability};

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
    /// A typed edge leaves or reaches the Token (a slot, a copy read's source, a derivation, a saying): something on
    /// the graph was written from its word, and would contradict the edited one.
    Referenced { node: NodeId },
    /// An open read holds every Token: an active offer, or the read of the current word start (as a mention edit's
    /// [`super::graph_edit::HeldByOpenRead`]). The same edit is accepted once no read holds it.
    Held { node: NodeId, by: OpenRead },
    /// A region is open on the graph.
    RegionOpen,
    /// The session has no token graph (a Token edit needs one).
    NoTokenGraph,
    /// The Token lacks a row its token gives it at push (not a Token this session wrote).
    MissingRows { node: NodeId },
    /// The graph refused the new token's rows; the edit was undone whole.
    RowsRefused { node: NodeId },
    /// The token-edit capability was claimed outside the logged edit route ([`TokenEditUnavailable`]).
    Unavailable,
    /// A stage keeps rows on Token nodes computed from the positions' state (`stage` names the first): a Token edit
    /// would leave them as computed from the old word, so it is refused until they are rebuilt by replay.
    ContextRows { stage: String },
    /// NOT a refusal: the edit was applied and logged, but the story's stores could not be rebuilt from the edited
    /// nodes (`crate::StorySession::reindex`), so the session is ended (`ComposedSession::broken`). Not reached after
    /// a Token edit's checks: it keeps the number of Tokens and their sentences (END is refused) and writes a word of
    /// the vocabulary, so the nodes stay a story the session's limits accept.
    Reindex(crate::story::IndexMismatch),
    /// The session refused before the edit was checked (after a failed push, during a push or a read, a graph
    /// without budgets): the edit route's own refusals, text until 17 Dec 2026, when the mention and slot edits move
    /// onto this entry point and the route's refusals become typed variants with theirs (NEW_NODE_IN_REGION).
    Session(String),
}

impl std::fmt::Display for GraphEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphEditError::NotAToken(n) => write!(f, "node {n} is not a Token node"),
            GraphEditError::OpenSentence { node } => write!(
                f,
                "Token {node} is in the open sentence: only a completed sentence's Tokens are edited"
            ),
            GraphEditError::End => {
                f.write_str("END closes a sentence: a Token edit cannot write or replace it")
            }
            GraphEditError::SpelledWord { token } => write!(
                f,
                "token {token} stands for a spelled word: its spelling is not a Token edit's"
            ),
            GraphEditError::OutsideVocabulary { token } => {
                write!(f, "token {token} is not a word of the base vocabulary")
            }
            GraphEditError::MentionsQuantity { node } => write!(
                f,
                "Token {node} mentions a quantity: edit the mention's value instead"
            ),
            GraphEditError::Referenced { node } => write!(
                f,
                "Token {node} is referenced on the graph (something was written from its word)"
            ),
            GraphEditError::Held { node, by } => write!(
                f,
                "Token {node} is {}: {by:?}; edit it once no read is open",
                super::graph_edit::HELD_BY_OPEN_READ
            ),
            GraphEditError::RegionOpen => f.write_str("a Token edit while a region is open"),
            GraphEditError::NoTokenGraph => f.write_str("a Token edit needs the token graph"),
            GraphEditError::MissingRows { node } => write!(f, "Token {node} lacks its token rows"),
            GraphEditError::RowsRefused { node } => {
                write!(f, "the graph refused Token {node}'s new rows (the edit was undone)")
            }
            GraphEditError::Unavailable => TokenEditUnavailable.fmt(f),
            GraphEditError::ContextRows { stage } => write!(
                f,
                "stage {stage} keeps rows on Tokens computed from the positions' state: a Token edit cannot rebuild them yet"
            ),
            GraphEditError::Reindex(e) => write!(
                f,
                "the edit was applied but the story's stores could not be rebuilt ({e}): the session is ended"
            ),
            GraphEditError::Session(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GraphEditError {}

/// What a Token edit is checked against: the end token, the open vocabulary's stand-in for a spelled word (none
/// without one), and the open sentence's node (Tokens after it are the open sentence's).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TokenBounds {
    pub(crate) end: u32,
    pub(crate) spelled: Option<u32>,
    pub(crate) open_from: NodeId,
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

/// The rows a node is given for its token alone, by dense type (`crate::token_graph::TokenGraph::token_rows`).
pub(crate) type TokenRows = Vec<(TypeId, Vec<f64>)>;

/// The capability to change a Token's word, claimed once per process ([`TokenEditCapability`]) when the first
/// composed session is constructed ([`token_edit_capability`]), before any of its graph handles exist.
static TOKEN_EDIT: std::sync::LazyLock<Option<TokenEditCapability>> =
    std::sync::LazyLock::new(TokenEditCapability::claim);

/// The token-edit capability was claimed outside this route: a Token edit could have been written unlogged, so no
/// composed session is built and no Token edit is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenEditUnavailable;

impl std::fmt::Display for TokenEditUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "the token-edit capability was claimed outside the logged edit route: Token edits are unavailable",
        )
    }
}

impl std::error::Error for TokenEditUnavailable {}

/// The capability, claimed here on the first call; refused if a caller outside this route claimed it first.
pub(crate) fn token_edit_capability() -> Result<&'static TokenEditCapability, TokenEditUnavailable>
{
    TOKEN_EDIT.as_ref().ok_or(TokenEditUnavailable)
}

/// Token node `node` takes word `token` and `rows`, the new token's rows: the node is then what a node given `token`
/// at push is, apart from its context's rows, which stay those of the sentence as it was read (ROLE filters, FIRST
/// first-pass states: read only from the open sentence's nodes). Checked whole first: a refusal changes nothing.
fn token_set(
    g: &mut Graph,
    bounds: TokenBounds,
    node: NodeId,
    token: u32,
    rows: &TokenRows,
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
    if g.is_referenced(node) {
        return Err(GraphEditError::Referenced { node });
    }
    if let Some(by) = token_held(g) {
        return Err(GraphEditError::Held { node, by });
    }
    // the node has every row the new token's rows replace (a Token node is given them at push): no row is added
    let old_rows = (rows.iter())
        .map(|(t, v)| match g.dense(node, *t) {
            Some(r) if r.len() == v.len() => Ok((*t, r.to_vec())),
            _ => Err(GraphEditError::MissingRows { node }),
        })
        .collect::<Result<TokenRows, _>>()?;
    let cap = token_edit_capability().map_err(|_| GraphEditError::Unavailable)?;
    g.retoken(cap, node, Token::from(token))
        .map_err(|e| match e {
            RetokenError::NotAToken(n) => GraphEditError::NotAToken(n),
            RetokenError::End => GraphEditError::End,
            RetokenError::RegionOpen => GraphEditError::RegionOpen,
        })?;
    if write_rows(g, node, rows).is_err() {
        // undone whole: the old token and rows back (each was accepted before, so neither can be refused)
        g.retoken(cap, node, Token::from(old))
            .expect("the old token was accepted");
        write_rows(g, node, &old_rows).expect("the old rows were accepted");
        return Err(GraphEditError::RowsRefused { node });
    }
    Ok(GraphEdit::TokenSet {
        node,
        old,
        new: token,
    })
}

fn write_rows(g: &mut Graph, node: NodeId, rows: &TokenRows) -> Result<(), qlm_wgraph::StateError> {
    rows.iter().try_for_each(|(t, v)| g.set_dense(node, *t, v))
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Applies graph edit `edit` through the logged edit route; refused, typed, with nothing changed.
    pub fn apply_graph_edit(&mut self, edit: GraphEditRequest) -> Result<(), GraphEditError> {
        match edit {
            GraphEditRequest::TokenSet { node, token } => {
                if let Some(stage) = self.context_row_stage() {
                    return Err(GraphEditError::ContextRows {
                        stage: stage.to_string(),
                    });
                }
                let bounds = self
                    .token_edit_bounds()
                    .ok_or(GraphEditError::NoTokenGraph)?;
                bounds.word(token)?;
                let rows = self.token_rows(token).ok_or(GraphEditError::NoTokenGraph)?;
                let mut typed = None;
                let out = self.edit_graph(|g| {
                    token_set(g, bounds, node, token, &rows).map_err(|e| {
                        let f = EditFailure::from(e.to_string());
                        typed = Some(e);
                        f
                    })
                });
                match out {
                    // the story's stores and the numeric step's word index are indexes of the words
                    Ok(()) => self
                        .reindex_after_token_edit()
                        .map_err(GraphEditError::Reindex),
                    Err(m) => Err(typed.unwrap_or(GraphEditError::Session(m))),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_wgraph::{Predict, StateBudgets};

    /// "0 1 END 2": a graph with budgets, a dense row type of width 2 on every Token, and the open sentence's node
    /// past them.
    fn graph() -> (Graph, TypeId, TokenBounds) {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 8,
            max_edges: 4,
            max_dense_values: 64,
        });
        let t = g.declare_dense("test.row", 2).unwrap();
        for tok in [0, 1, 3, 2] {
            g.add(tok);
            let n = *g.token_nodes().last().unwrap();
            g.set_dense(n, t, &[tok as f64, 0.0]).unwrap();
        }
        let bounds = TokenBounds {
            end: 3,
            spelled: None,
            open_from: 3,
        };
        (g, t, bounds)
    }

    /// A refusal while writing the rows (here a non-finite value, which the graph refuses) undoes the edit whole:
    /// the old word and rows are back.
    #[test]
    fn a_refused_row_write_undoes_the_edit_whole() {
        let (mut g, t, bounds) = graph();
        let before = (g.token(0), g.dense(0, t).map(<[f64]>::to_vec));
        let rows = vec![(t, vec![f64::NAN, 0.0])];
        assert_eq!(
            token_set(&mut g, bounds, 0, 1, &rows),
            Err(GraphEditError::RowsRefused { node: 0 })
        );
        assert_eq!((g.token(0), g.dense(0, t).map(<[f64]>::to_vec)), before);
        assert_eq!(g.successor(0), Some(1), "the next token is unchanged");
        // the same edit with valid rows is accepted
        let rows = vec![(t, vec![1.0, 0.0])];
        assert!(token_set(&mut g, bounds, 0, 1, &rows).is_ok());
        assert_eq!(g.token(0), Some(1));
    }

    #[test]
    fn a_token_without_its_rows_is_refused() {
        let (mut g, t, bounds) = graph();
        let rows = vec![(t, vec![1.0, 0.0, 0.0])];
        assert_eq!(
            token_set(&mut g, bounds, 0, 1, &rows),
            Err(GraphEditError::MissingRows { node: 0 })
        );
        assert_eq!(g.token(0), Some(0));
    }
}
