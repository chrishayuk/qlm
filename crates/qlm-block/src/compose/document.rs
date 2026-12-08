//! **The document.** The one per-document state of a composed session, shared by every stage:
//! the base token stream, which tokens have occurred, the word stream, and the document's working
//! graph (typed state: entities, quantities, results). Stages read it; the session alone writes the
//! token and word streams, before any stage observes the token. No stage keeps a private copy of
//! the token stream.

use qlm_wgraph::{shared_graph, Graph, SharedGraph, StateBudgets};

/// A document's shared state. Its working graph is a [`SharedGraph`]: the slot memory of a
/// composed session writes its entities into the same graph.
pub struct Document {
    tokens: Vec<u32>,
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
            seen: Vec::new(),
            words: Vec::new(),
            graph,
        }
    }
    /// The base tokens pushed so far, in order.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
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
    /// Append a base token (and its word, when the session reads a word stream).
    pub fn push(&mut self, tok: u32, word: Option<String>) {
        self.tokens.push(tok);
        let i = tok as usize;
        if i >= self.seen.len() {
            self.seen.resize(i + 1, false);
        }
        self.seen[i] = true;
        if let Some(w) = word {
            self.words.push(w);
        }
    }
}
