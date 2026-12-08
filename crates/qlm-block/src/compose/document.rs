//! **The document.** The one per-document state of a composed session, shared by every stage:
//! the base token stream, which tokens have occurred, the word stream, and the document's working
//! graph (typed state: entities, quantities, results). Stages read it; the session alone writes the
//! token and word streams, before any stage observes the token. No stage keeps a private copy of
//! the token stream.
//!
//! **One graph per document.** When the base story session writes its Token and Sentence nodes
//! into the document's graph ([`Document::with_token_nodes`], the default of
//! [`super::Composition::session`]), the token stream *is* the graph's Token nodes: the document
//! keeps no array of its own and reads token identity from the nodes. Otherwise (the array read
//! path, the parity reference) it keeps the token array.

use qlm_wgraph::{shared_graph, Graph, SharedGraph, StateBudgets};

/// A document's shared state. Its working graph is a [`SharedGraph`]: the slot memory of a
/// composed session writes its entities into the same graph.
pub struct Document {
    /// The base tokens, when they are not the graph's Token nodes.
    tokens: Vec<u32>,
    /// Whether the base tokens are the graph's Token nodes ([`Document::with_token_nodes`]).
    token_nodes: bool,
    /// With the tokens on the graph: the Token nodes the document has accepted (each push must
    /// find exactly one more).
    accepted: usize,
    seen: Vec<bool>,
    words: Vec<String>,
    graph: SharedGraph,
}

impl std::fmt::Debug for Document {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Document")
            .field("tokens", &self.tokens.len())
            .field("words", &self.words.len())
            .finish()
    }
}

impl Document {
    /// An empty document whose working graph is bounded by `budgets`.
    pub fn new(budgets: StateBudgets) -> Self {
        Self::on(shared_graph(budgets))
    }
    /// An empty document over the working graph `graph`.
    pub fn on(graph: SharedGraph) -> Self {
        Document {
            tokens: Vec::new(),
            token_nodes: false,
            accepted: 0,
            seen: Vec::new(),
            words: Vec::new(),
            graph,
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
            token_nodes: true,
            accepted,
            ..Self::on(graph)
        }
    }
    /// Whether the base tokens are the graph's Token nodes.
    pub fn tokens_on_graph(&self) -> bool {
        self.token_nodes
    }
    /// Base tokens pushed so far.
    pub fn len(&self) -> usize {
        match self.token_nodes {
            true => self.graph.borrow().token_nodes().len(),
            false => self.tokens.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The base tokens pushed so far, in order (read from the Token nodes when they are on the
    /// graph).
    pub fn tokens(&self) -> Vec<u32> {
        self.last_tokens(usize::MAX)
    }
    /// The last `k` base tokens (fewer at the start), in order.
    pub fn last_tokens(&self, k: usize) -> Vec<u32> {
        if !self.token_nodes {
            return self.tokens[self.tokens.len().saturating_sub(k)..].to_vec();
        }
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
    /// Append a base token (and its word, when the session reads a word stream). With the tokens
    /// on the graph, `tok` must be the token of the graph's last Token node (written by the base
    /// story session just before): exactly one Token node more than the document has accepted,
    /// holding `tok`. Refused otherwise, with nothing changed.
    pub fn push(&mut self, tok: u32, word: Option<String>) -> Result<(), String> {
        if self.token_nodes {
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
            drop(g);
            self.accepted += 1;
        } else {
            self.tokens.push(tok);
        }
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
