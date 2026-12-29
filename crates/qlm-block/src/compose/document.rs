//! **The document.** The one per-document state of a composed session, shared by every stage:
//! the base token stream and the document's working graph (typed state: entities, quantities,
//! results). Stages read it; the session alone writes the token stream, before any stage observes
//! the token. No stage keeps a private copy of the token stream, and the document keeps no word
//! stream: a word is read from its Token node (the base word's text, a spelled word's symbols).
//!
//! **One graph per document.** The token stream *is* the graph's Token nodes: the document keeps no array of
//! its own and reads token identity from the nodes. In a composed session the base story session writes them
//! ([`Document::with_token_nodes`]); a document on its own ([`Document::new`], a stage's tests) writes one per
//! pushed token itself.

use crate::state::{shared_graph, Graph, SharedGraph, StateBudgets};

/// A document's shared state. Its working graph is a [`SharedGraph`]: the slot memory of a
/// composed session writes its entities into the same graph.
pub struct Document {
    /// Whether the document writes its own Token nodes (no base story session does).
    writes_tokens: bool,
    /// The Token nodes the document has accepted (each push must find, or make, exactly one more).
    accepted: usize,
    /// For a document that writes its own Tokens and was asked to keep sentences: the open
    /// sentence and how many Tokens it holds.
    sentence: Option<(crate::state::NodeId, usize)>,
    graph: SharedGraph,
}

impl std::fmt::Debug for Document {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Document")
            .field("tokens", &self.accepted)
            .finish()
    }
}

impl Document {
    /// An empty document over a new working graph bounded by `budgets`, which writes its own Token nodes.
    pub fn new(budgets: StateBudgets) -> Self {
        Document {
            writes_tokens: true,
            accepted: 0,
            sentence: None,
            graph: shared_graph(budgets),
        }
    }

    /// For a document that writes its own Tokens: begin a sentence as a session does
    /// ([`crate::cycle::begin_sentence`]), and from now on make each pushed Token its member. Refused
    /// for a document whose Tokens a session writes (its sentences are the session's).
    pub fn begin_sentence(&mut self) -> Result<(), String> {
        if !self.writes_tokens {
            return Err("a session writes this document's sentences".into());
        }
        let sentence =
            crate::cycle::begin_sentence(&mut self.graph.borrow_mut(), "compose.sentence")
                .map_err(|e| format!("{e:?}"))?;
        self.sentence = Some((sentence, 0));
        Ok(())
    }
    /// An empty document over the working graph `graph`, whose Token nodes are the document's
    /// base tokens: the base story session writes them there ([`crate::StorySession::on_graph`])
    /// and nothing else adds tokens to it.
    ///
    /// The graph's Token nodes already there are the document's tokens so far; every later
    /// [`Document::push`] must find exactly one new Token node.
    pub fn with_token_nodes(graph: SharedGraph) -> Self {
        let accepted = graph.borrow().token_nodes().len();
        Document {
            writes_tokens: false,
            accepted,
            sentence: None,
            graph,
        }
    }
    /// Base tokens pushed so far.
    pub fn len(&self) -> usize {
        self.graph.borrow().token_nodes().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The base tokens pushed so far, in order (read from the Token nodes).
    pub fn tokens(&self) -> Vec<u32> {
        self.last_tokens(usize::MAX)
    }
    /// The last `k` base tokens (fewer at the start), in order.
    pub fn last_tokens(&self, k: usize) -> Vec<u32> {
        let g = self.graph.borrow();
        let nodes = g.token_nodes();
        (nodes[nodes.len().saturating_sub(k)..].iter())
            .map(|&n| g.token(n).expect("a token node") as u32)
            .collect()
    }
    /// The document's working graph.
    pub fn graph(&self) -> std::cell::Ref<'_, Graph> {
        self.graph.borrow()
    }
    /// The working graph, borrowed only if no write is in progress (a read in progress elsewhere).
    pub fn try_graph(&self) -> Result<std::cell::Ref<'_, Graph>, std::cell::BorrowError> {
        self.graph.try_borrow()
    }
    /// The working graph to write: the engine's own mechanisms only. A caller changes the graph through the logged
    /// edit route ([`super::ComposedSession::apply_graph_edit`]); a write outside it would be an unlogged
    /// intervention (and the next reconstruction refuses one that changed a Token's word: the words come from the
    /// log). Public only to this crate's own tests (feature `reconstruct-fault`), which use it to set up states.
    #[cfg(not(feature = "reconstruct-fault"))]
    pub(crate) fn graph_mut(&self) -> std::cell::RefMut<'_, Graph> {
        self.graph.borrow_mut()
    }
    /// See the build without the feature: public here only for this crate's own tests.
    #[cfg(feature = "reconstruct-fault")]
    pub fn graph_mut(&self) -> std::cell::RefMut<'_, Graph> {
        self.graph.borrow_mut()
    }
    /// A handle to the working graph (for a mechanism of this crate that writes into it): as [`Self::graph_mut`].
    #[cfg(not(feature = "reconstruct-fault"))]
    pub(crate) fn shared(&self) -> SharedGraph {
        self.graph.clone()
    }
    /// See the build without the feature: public here only for this crate's own tests.
    #[cfg(feature = "reconstruct-fault")]
    pub fn shared(&self) -> SharedGraph {
        self.graph.clone()
    }
    /// Append a base token. `tok` must be the token of
    /// the graph's last Token node: exactly one Token node more than the document has accepted, holding `tok`
    /// (written by the base story session just before, or by the document itself when it writes its own).
    /// Refused otherwise, with nothing changed.
    pub fn push(&mut self, tok: u32) -> Result<(), String> {
        if self.writes_tokens {
            let g = self.graph.borrow();
            if g.open_regions() != 0 {
                return Err("cannot append a document token inside a region".into());
            }
            let sequence = g.token_sequence().map_err(|e| format!("{e:?}"))?;
            let previous = sequence.last().copied();
            if sequence.len() != self.accepted || previous != g.current() {
                return Err("document append cursor disagrees with sequence".into());
            }
            g.room_for_token_after_discard(&[], 0)
                .map_err(|e| format!("{e:?}"))?;
            drop(g);
            crate::token_graph::push(&self.graph, tok as usize, self.sentence, |_, _| {})
                .without_text();
            if let Some((_, len)) = &mut self.sentence {
                *len += 1;
            }
        }
        {
            let g = self.graph.borrow();
            let nodes = g.token_nodes();
            if nodes.len() != self.accepted + 1 {
                return Err(format!(
                    "the document has accepted {} Token nodes and the graph holds {}: one new Token node is expected",
                    self.accepted,
                    nodes.len()
                ));
            }
            let last = nodes.last().and_then(|&n| g.token(n));
            if last != Some(tok as i64) {
                return Err(format!(
                    "the document's last Token node holds {last:?}, not the pushed token {tok}"
                ));
            }
        }
        self.accepted += 1;
        Ok(())
    }
}

#[test]
fn standalone_document_refuses_an_exhausted_link_before_appending() {
    let mut doc = Document::new(StateBudgets {
        max_nodes: 4,
        max_edges: 0,
        max_dense_values: 0,
    });
    doc.push(3).unwrap();
    let before = doc.graph().token_sequence().unwrap();
    let revision = doc.graph().mutation_revision();
    assert_eq!(
        crate::lexical::cause(&doc.graph(), before[0]),
        Some(crate::lexical::FormlessCause::NoTextPolicy)
    );
    assert!(doc.push(4).unwrap_err().contains("max_edges"));
    assert_eq!(doc.graph().token_sequence().unwrap(), before);
    assert_eq!(doc.tokens(), [3]);
    assert_eq!(revision, doc.graph().mutation_revision());
}
