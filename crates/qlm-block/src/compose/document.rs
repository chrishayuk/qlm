//! **The document.** The one per-document state of a composed session, shared by every stage:
//! the base token stream, which tokens have occurred, the word stream, and the document's working
//! graph (typed state: entities, quantities, results). Stages read it; the session alone writes the
//! token and word streams, before any stage observes the token. No stage keeps a private copy of
//! the token stream.
//!
//! **One graph per document.** The token stream *is* the graph's Token nodes: the document keeps no array of
//! its own and reads token identity from the nodes. In a composed session the base story session writes them
//! ([`Document::with_token_nodes`]); a document on its own ([`Document::new`], a stage's tests) writes one per
//! pushed token itself.

use qlm_wgraph::{shared_graph, Graph, SharedGraph, StateBudgets};

/// A document's shared state. Its working graph is a [`SharedGraph`]: the slot memory of a
/// composed session writes its entities into the same graph.
pub struct Document {
    /// Whether the document writes its own Token nodes (no base story session does).
    writes_tokens: bool,
    /// The Token nodes the document has accepted (each push must find, or make, exactly one more).
    accepted: usize,
    seen: Vec<bool>,
    words: Vec<String>,
    graph: SharedGraph,
}

impl std::fmt::Debug for Document {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Document")
            .field("tokens", &self.accepted)
            .field("words", &self.words.len())
            .finish()
    }
}

impl Document {
    /// An empty document over a new working graph bounded by `budgets`, which writes its own Token nodes.
    pub fn new(budgets: StateBudgets) -> Self {
        Document {
            writes_tokens: true,
            accepted: 0,
            seen: Vec::new(),
            words: Vec::new(),
            graph: shared_graph(budgets),
        }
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
            seen: Vec::new(),
            words: Vec::new(),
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
    /// Whether `tok` has occurred in the document.
    pub fn seen(&self, tok: u32) -> bool {
        self.seen.get(tok as usize).copied().unwrap_or(false)
    }
    /// The words read so far (base words by their text, spelled words assembled; empty when the
    /// session reads no word stream).
    pub fn words(&self) -> &[String] {
        &self.words
    }
    /// The document's working graph.
    pub fn graph(&self) -> std::cell::Ref<'_, Graph> {
        self.graph.borrow()
    }
    pub fn graph_mut(&self) -> std::cell::RefMut<'_, Graph> {
        self.graph.borrow_mut()
    }
    /// A handle to the working graph (for a mechanism that writes into it).
    pub fn shared(&self) -> SharedGraph {
        self.graph.clone()
    }
    /// Append a base token (and its word, when the session reads a word stream). `tok` must be the token of
    /// the graph's last Token node: exactly one Token node more than the document has accepted, holding `tok`
    /// (written by the base story session just before, or by the document itself when it writes its own).
    /// Refused otherwise, with nothing changed.
    pub fn push(&mut self, tok: u32, word: Option<String>) -> Result<(), String> {
        if self.writes_tokens {
            self.graph.borrow_mut().add(tok as i64);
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
        let i = tok as usize;
        if i >= self.seen.len() {
            self.seen.resize(i + 1, false);
        }
        self.seen[i] = true;
        if let Some(w) = word {
            self.words.push(w);
        }
        Ok(())
    }
}
