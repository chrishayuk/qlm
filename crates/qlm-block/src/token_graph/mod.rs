//! **Token prediction over the working graph** (review 2026-12-08, compromises 3 and 4).
//!
//! A session on the [`ReadPath::Graph`] path writes every token it takes into a working graph
//! ([`qlm_wgraph::Graph`]) as a Token node, through the graph's own token index ([`Graph::add`]),
//! with the rows the block reads. The block's attention addresses those nodes through the common
//! [`qlm_wgraph::Address`] contract ([`BlockAttention`]) instead of indexing token arrays, and its
//! reads sum the value rows of the nodes addressed ([`Graph::read_dense`]). Dense kernels do the
//! arithmetic; the graph holds the identity, the rows and the order they operate on.
//!
//! ## What is on the graph
//!
//! - **Token nodes.** One per token taken, in order ([`Graph::add`]: the token index, with its
//!   statistical features). Each carries
//!   - the exact attribute [`POSITION`]: its position in its sentence (0-based);
//!   - the dense row [`KEY`] (width q1): the token's addressing vector, the representation the
//!     block's attention reads as query and key (`eq1`, [`crate::Addressing::vector`]);
//!   - the dense row [`VALUE`] (width d): the token's row of the value table
//!     ([`Model::value_table`]), what the primary read sums;
//!   - where the model reads them, the dense rows [`EMBED`] (the embedding, read by first-pass
//!     states on a model with a value table) and `block.value.head{i}` ([`HEAD_VALUE`]: further
//!     head `i`'s values).
//! - **Sentence nodes** ([`NodeKind::Sentence`]). One per sentence, written before its first
//!   token. It carries START's rows: it is START, the query at a sentence's first position and
//!   the optional START read candidate. Tokens name their Sentence through
//!   `sequence.in_sentence` and their next occurrence through `sequence.precedes`.
//! - **Attention scoring and routing.** [`BlockAttention`] scores the sentence's token nodes
//!   (and the self and START candidates) for the query node from their rows and their distances
//!   in the token index; [`crate::Model::route_on_graph`] turns the scores into the route with the
//!   same selection and weighting as the array path. Further heads are addressed the same way
//!   under their own relevance and candidates ([`crate::Model::head_route_on_graph`]).
//! - **The reads.** The primary read, a first-pass state's embedding read and the further heads'
//!   reads sum `weight · row` over the route's nodes, with the rows taken from those nodes
//!   (`read.rs`).
//! - **One graph per document.** A composed session's base story writes these nodes into the
//!   document's working graph ([`crate::StorySession::on_graph`], the default of
//!   [`crate::compose::Composition::session`]), beside the stages' entities, quantities and
//!   results; the document reads its tokens from them ([`crate::compose::Document`]).
//!
//! - **First-pass and role state.** Incremental reads recover first-pass states
//!   from query nodes and role filters from the preceding token. Story reads
//!   can cache projections for a given graph revision.
//!
//! ## Dense kernels and positional indexes
//!
//! - Routes name sentence positions. Incremental reads map them to the
//!   sentence's nodes before consuming the corresponding rows.
//! - The transform and readout use temporary dense rows. The cached
//!   prediction belongs to the graph revision that produced it.
//! - Sentence batches visit the graph before each target is appended. The
//!   decoder keeps its row grouping. Only the test feature enables array reads.
//!
//! ## Bounds
//!
//! A token graph holds at most `max_tokens` token nodes (caller-supplied), one sentence node per
//! sentence (at most `max_tokens + 1`), and their rows ([`budgets`], [`row_width`]). Tokens and
//! sentences are never written inside an open region. A refused write changes nothing.
//!
//! ## Parity
//!
//! The scores are computed by the same arithmetic as the array path ([`crate::Addressing::query`],
//! [`crate::Addressing::key_score`], [`crate::Addressing::pair_score`]) on the same vectors, and
//! the reads sum the same rows in the same order (`out += w · x` from zero), so the routes,
//! reads, readout inputs and logits of the two paths are equal bit for bit
//! (`tests/token_graph.rs`, `tests/graph_reads.rs`, `tests/compose_sections.rs`).

mod attention;
mod order;
mod read;

pub use attention::BlockAttention;
pub(crate) use read::{Reads, Table};

use crate::model::Model;

use qlm_wgraph::basics::{NodeId, Token, TypeId};
use qlm_wgraph::{
    Graph, Mode, NodeKind, Predict, Provenance, SharedGraph, StateBudgets, StateError,
};
use std::cell::RefCell;
use std::rc::Rc;

/// The dense type of the addressing vectors on token and sentence nodes.
/// The family of the block's rows and relations on Tokens: every name of it starts with this.
pub const BLOCK_PREFIX: &str = "block.";
pub const KEY: &str = "block.address";
/// The dense type of the value rows the primary read sums: the model's value table
/// ([`Model::value_table`]) row of the node's token (START's on a sentence node).
pub const VALUE: &str = "block.value";
/// The dense type of the embedding rows a first-pass state reads, on models whose value table
/// is not the embedding and that keep first-pass states (further heads, a contextual value or a
/// story read).
pub const EMBED: &str = "block.embed";
/// The prefix of the dense types of further heads' value rows: head `i`'s is `block.value.head{i}`.
pub const HEAD_VALUE: &str = "block.value.head";
/// The exact attribute holding a token node's position in its sentence.
pub const POSITION: &str = "block.position";
/// The prefix of the dense types of the role blocks' filter states: block `i`'s (an occurrence block, which
/// keeps a filter) is `block.role{i}`, its prediction and its posterior after the node's token
/// ([`crate::role::RoleFilter`]), on every token node; at a sentence start the filters are the model's start.
pub const ROLE: &str = "block.role";
/// The dense type of the first-pass states ([`crate::heads`]) of a model that keeps them
/// ([`Model::second_pass`]): position p's state is a row on its query node (the sentence node for p = 0, else
/// the token node at p - 1), written when position p's token is taken.
pub const FIRST: &str = "block.first";

/// Incremental reads address Token nodes under an explicit bound.
/// The crate's parity tests also build an independent array reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadPath {
    #[cfg(feature = "reconstruct-fault")]
    Array,
    Graph {
        max_tokens: usize,
    },
}

/// The dense types a token graph writes on each of its nodes, with the table each row comes
/// from (the addressing row, then the value rows).
#[derive(Clone, Debug)]
struct RowTypes {
    key: TypeId,
    value: TypeId,
    embed: Option<TypeId>,
    heads: Vec<TypeId>,
    first: Option<TypeId>,
    /// Per role block: its filter's row type (occurrence blocks), or none.
    roles: Vec<Option<TypeId>>,
}

/// The working graph of one session's tokens (see the module).
pub struct TokenGraph {
    // Inductive proof, only for a fresh graph. Issuing a writable
    // handle permanently revokes it. No extra token or edge store.
    private_order: std::cell::Cell<bool>,
    // Only for the API returning a borrowed slice of word ids. Prediction,
    // fitting and inspection address Token nodes without initialising it.
    projected_words: std::cell::OnceCell<Vec<usize>>,
    graph: SharedGraph,
    rows: RowTypes,
    position: TypeId,
    /// Values per node, including any additional fitting embedding.
    width: usize,
    max_tokens: usize,
    /// Token nodes written by this token graph.
    tokens: usize,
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
            .field("tokens", &self.tokens)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

/// Whether `m`'s first-pass states read the embedding apart from the value table.
fn needs_embed(m: &Model) -> bool {
    m.values.is_some() && (m.second_pass() || m.story_read.is_some())
}

/// Values a token graph of `m` stores per node (token or sentence): the addressing row (q1),
/// the value row (d), and the embedding row and each further head's value row where the model
/// reads them (d each).
pub fn row_width(m: &Model) -> usize {
    let tables = 1 + usize::from(needs_embed(m)) + m.heads.len();
    let first = if m.second_pass() {
        m.first_pass_width()
    } else {
        0
    };
    m.address.q1 + tables * m.d() + first + role_rows(m).iter().flatten().sum::<usize>()
}

/// Per role block, the width of its filter's row (twice its states, for an occurrence block), or none.
fn role_rows(m: &Model) -> Vec<Option<usize>> {
    (m.roles.iter())
        .map(|r| match (&r.hmm, r.kind) {
            (Some(h), crate::role::RoleKind::Occurrence) => Some(2 * h.k),
            _ => None,
        })
        .collect()
}

/// Membership and at most one outgoing successor per Token.
pub(crate) const SEQUENCE_EDGES: usize = 2;

/// The typed-state budgets of a token graph of `max_tokens` tokens whose nodes carry `width`
/// values ([`row_width`]): one sentence node per token and one more, and the rows of every node.
pub fn budgets(max_tokens: usize, width: usize) -> StateBudgets {
    let nodes = max_tokens.saturating_add(1);
    StateBudgets {
        max_nodes: nodes,
        max_edges: SEQUENCE_EDGES,
        max_dense_values: nodes.saturating_add(max_tokens).saturating_mul(width),
    }
}

/// `a` and `b` together: the budgets of a graph holding both (use the larger edge limit for separate populations).
pub fn add_budgets(a: StateBudgets, b: StateBudgets) -> StateBudgets {
    StateBudgets {
        max_nodes: a.max_nodes.saturating_add(b.max_nodes),
        max_edges: a.max_edges.max(b.max_edges),
        max_dense_values: a.max_dense_values.saturating_add(b.max_dense_values),
    }
}

/// A new shared working graph for `m`'s tokens under `budgets`: its end token is the model's
/// END, so the token index's sentence features agree with the model's sentences.
pub fn model_graph(m: &Model, budgets: StateBudgets) -> SharedGraph {
    let mut g = Graph::new(&[], vec![], vec![], m.end() as Token, true, Predict::Final);
    g.set_state_budgets(budgets);
    Rc::new(RefCell::new(g))
}

impl TokenGraph {
    /// An empty token graph for `m`'s tokens, holding at most `max_tokens` tokens, with its first
    /// sentence begun, on a new graph of its own ([`budgets`]).
    pub fn new(m: &Model, max_tokens: usize) -> Result<Self, StateError> {
        let graph = model_graph(m, budgets(max_tokens, row_width(m)));
        Self::with_rows(m, graph, max_tokens, needs_embed(m), row_width(m), true)
    }

    /// As [`TokenGraph::new`], writing into an existing working graph (a composed session's
    /// document graph), whose budgets must cover its other contents and these tokens
    /// ([`budgets`] of `max_tokens` and [`row_width`]). The graph should be made with the
    /// model's END as its end token ([`model_graph`]). Refused: a graph without budgets, a
    /// region open, row types declared with other widths, or no room for the first sentence.
    pub fn on(m: &Model, graph: SharedGraph, max_tokens: usize) -> Result<Self, StateError> {
        Self::with_rows(m, graph, max_tokens, needs_embed(m), row_width(m), false)
    }

    /// Compiling first-pass features may need the embedding even when the
    /// current model has a separate value table and no contextual read yet.
    pub(crate) fn for_features(m: &Model, n: usize) -> Result<Self, StateError> {
        if m.values.is_none() || needs_embed(m) {
            return Self::new(m, n);
        }
        let width = row_width(m)
            .checked_add(m.d())
            .ok_or(StateError::Malformed("feature width"))?;
        Self::with_rows(m, model_graph(m, budgets(n, width)), n, true, width, true)
    }

    fn with_rows(
        m: &Model,
        graph: SharedGraph,
        max_tokens: usize,
        embedding: bool,
        width: usize,
        private: bool,
    ) -> Result<Self, StateError> {
        let (rows, position) = {
            let mut g = graph.borrow_mut();
            let d = m.d();
            let rows = RowTypes {
                key: g.declare_dense(KEY, m.address.q1)?,
                value: g.declare_dense(VALUE, d)?,
                embed: match embedding {
                    true => Some(g.declare_dense(EMBED, d)?),
                    false => None,
                },
                heads: (0..m.heads.len())
                    .map(|i| g.declare_dense(&format!("{HEAD_VALUE}{i}"), d))
                    .collect::<Result<_, _>>()?,
                first: match m.second_pass() {
                    true => Some(g.declare_dense(FIRST, m.first_pass_width())?),
                    false => None,
                },
                roles: (role_rows(m).into_iter().enumerate())
                    .map(|(i, w)| {
                        w.map(|w| g.declare_dense(&format!("{ROLE}{i}"), w))
                            .transpose()
                    })
                    .collect::<Result<_, _>>()?,
            };
            (
                rows,
                g.types
                    .try_id(POSITION)
                    .ok_or(StateError::Budget("type names"))?,
            )
        };
        let mut tg = TokenGraph {
            private_order: std::cell::Cell::new(private),
            projected_words: Default::default(),
            graph,
            rows,
            position,
            width,
            max_tokens,
            tokens: 0,
            sentence: 0,
            len: 0,
        };
        tg.begin_sentence(m)?;
        Ok(tg)
    }

    /// The working graph, to read (borrowed for as long as the returned guard lives).
    pub fn graph_ref(&self) -> std::cell::Ref<'_, Graph> {
        self.graph.borrow()
    }
    /// The working graph's shared (writable) handle: the engine's own mechanisms only. A composed session's graph
    /// changes only through its logged edit route (see [`crate::compose::Document::graph_mut`]). Public only to this
    /// crate's own tests (feature `reconstruct-fault`).
    #[cfg(not(feature = "reconstruct-fault"))]
    pub(crate) fn graph(&self) -> SharedGraph {
        self.private_order.set(false);
        self.graph.clone()
    }
    /// See the build without the feature: public here only for this crate's own tests.
    #[cfg(feature = "reconstruct-fault")]
    pub fn graph(&self) -> SharedGraph {
        self.private_order.set(false);
        self.graph.clone()
    }
    /// The dense type of the addressing rows ([`KEY`]).
    pub fn key(&self) -> TypeId {
        self.rows.key
    }
    /// The dense type of the primary read's value rows ([`VALUE`]).
    pub fn value(&self) -> TypeId {
        self.rows.value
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
    /// Token nodes written so far.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// The query node of the next position: the current sentence's last token node, or the
    /// sentence node (START) before its first token.
    pub fn query(&self) -> NodeId {
        self.try_query().expect("valid sentence")
    }

    /// Resolve the query without assuming that the shared graph is intact.
    pub fn try_query(&self) -> Result<NodeId, StateError> {
        self.query_in(&self.graph.borrow())
    }

    /// Before a session transition, validate the whole chain and the active
    /// sentence suffix. A broken cursor must never splice a new branch.
    pub fn validate_sequence(&self) -> Result<(), StateError> {
        let g = self.graph.borrow();
        if self.private_order.get()
            && g.token_nodes().len() == self.tokens
            && g.current() == g.token_nodes().last().copied()
        {
            return Ok(());
        }
        let order = g.token_sequence()?;
        let active = g.sentence_order(self.sentence)?;
        if order.last().copied() != g.current()
            || active.len() != self.len
            || !order.ends_with(&active)
        {
            return Err(StateError::Malformed("inconsistent document cursor"));
        }
        for n in order {
            g.sentence_of(n)?;
        }
        Ok(())
    }

    fn query_in(&self, g: &Graph) -> Result<NodeId, StateError> {
        let nodes = self.order(g)?;
        match nodes.last() {
            Some(&n) => Ok(n),
            None if self.len == 0 => Ok(self.sentence),
            None => Err(StateError::Malformed("missing sentence members")),
        }
    }

    /// The sentence position of a node addressed by [`BlockAttention`] in the current sentence:
    /// a token node's position, or [`crate::START_NODE`] for the sentence node.
    pub fn position_of(&self, g: &Graph, n: NodeId) -> usize {
        if n == self.sentence {
            return crate::START_NODE;
        }
        g.sentence_order(self.sentence)
            .expect("valid sentence")
            .iter()
            .position(|&t| t == n)
            .expect("addressed sentence member")
    }

    /// Resolve the route against the very same membership and order as attention.
    pub fn positions_of(&self, g: &Graph, nodes: impl Iterator<Item = NodeId>) -> Vec<usize> {
        let order = self.order(g).expect("valid sentence");
        let mut next = 0;
        nodes
            .map(|n| {
                if n == self.sentence {
                    return crate::START_NODE;
                }
                let pos = if order.get(next) == Some(&n) {
                    next
                } else if matches!(&order, std::borrow::Cow::Borrowed(_)) {
                    order.binary_search(&n).expect("verified append order")
                } else {
                    order
                        .iter()
                        .position(|&x| x == n)
                        .expect("addressed sentence member")
                };
                next = pos + 1;
                pos
            })
            .collect()
    }

    /// Writes the next position's first-pass state `s` on its query node ([`TokenGraph::query`]), when its token
    /// is taken. Refused (nothing written) on a graph that keeps no first-pass states, inside an open region or
    /// beyond the dense budget; the token's [`TokenGraph::check_token`] covers it ([`row_width`] counts the row).
    pub(crate) fn set_first(&self, s: &[f64]) -> Result<(), StateError> {
        let t = (self.rows.first).ok_or(StateError::Malformed(
            "a token graph that keeps no first-pass states",
        ))?;
        let n = self.query();
        self.graph.borrow_mut().set_dense(n, t, s)
    }

    /// Which of the token ids `0..n` are on the graph's Token nodes (every sentence's, END included): the story's
    /// seen set ([`crate::mix::seen_tokens`]); an id outside `0..n` is left out.
    pub fn seen(&self, n: usize) -> Vec<bool> {
        crate::mix::seen_tokens(&self.graph.borrow(), n).0
    }

    /// The last `k` tokens on the graph (every sentence's, END included), most recent first; fewer if there are
    /// fewer.
    pub fn last_tokens(&self, k: usize) -> Vec<usize> {
        let g = self.graph.borrow();
        let toks = g.token_sequence().expect("valid document sequence");
        (toks.iter().rev().take(k))
            .map(|&n| g.token(n).expect("a token node") as usize)
            .collect()
    }

    /// Compare every occurrence before trusting a derived sentence.
    pub fn sentence_matches(&self, ids: &[usize]) -> bool {
        let g = self.graph.borrow();
        g.sentence_order(self.sentence).is_ok_and(|ns| {
            ns.len() == ids.len()
                && ns
                    .iter()
                    .zip(ids)
                    .all(|(&n, &w)| g.token(n) == Some(w as Token))
        })
    }

    pub(crate) fn projected_words(&self) -> std::borrow::Cow<'_, [usize]> {
        // A writable handle might have changed the order since projection.
        // Outstanding borrows keep the original slice alive across that edit.
        if let Some(words) = self.projected_words.get() {
            if !self.private_order.get() && !self.sentence_matches(words) {
                return std::borrow::Cow::Owned(self.sentence_tokens());
            }
        }
        std::borrow::Cow::Borrowed(self.projected_words.get_or_init(|| self.sentence_tokens()))
    }

    pub fn sentence_tokens(&self) -> Vec<usize> {
        let g = self.graph.borrow();
        self.order(&g)
            .expect("valid sentence")
            .iter()
            .map(|&n| g.token(n).expect("a token node") as usize)
            .collect()
    }

    /// The role blocks' filters after the current sentence's tokens: read from the last token's node, or the
    /// model's start filters at the sentence's start ([`ROLE`]).
    pub(crate) fn role_filters(&self, m: &Model) -> Vec<crate::role::RoleFilter> {
        if self.len == 0 || self.rows.roles.iter().all(Option::is_none) {
            return m.role_filters();
        }
        let g = self.graph.borrow();
        let n = self.query();
        (m.roles.iter().zip(&self.rows.roles))
            .map(|(r, t)| match t {
                Some(t) => crate::role::RoleFilter::from_row(
                    g.dense(n, *t).expect("a filter row on every token node"),
                ),
                None => r.start(),
            })
            .collect()
    }

    /// Writes the role filters `fs` (after token node `n`'s token) on `n`. Refused (nothing written) inside an
    /// open region or beyond the dense budget; the token's [`TokenGraph::check_token`] covers it.
    pub(crate) fn set_role_filters(
        &self,
        n: NodeId,
        fs: &[crate::role::RoleFilter],
    ) -> Result<(), StateError> {
        let mut g = self.graph.borrow_mut();
        for (f, t) in fs.iter().zip(&self.rows.roles) {
            if let Some(t) = t {
                g.set_dense(n, *t, &f.to_row())?;
            }
        }
        Ok(())
    }

    /// The first-pass states of the current sentence's positions so far, read from their nodes; a position's own
    /// state, appended by [`crate::heads::FirstPassStore::push_state`] while it is read, is held until its token is
    /// taken ([`TokenGraph::set_first`]).
    pub(crate) fn first_rows<'a>(&'a self, g: &'a Graph) -> GraphFirst<'a> {
        GraphFirst {
            tg: self,
            g,
            order: if self.rows.first.is_some() {
                self.order(g).expect("valid sentence")
            } else {
                std::borrow::Cow::Borrowed(&[])
            },
            current: None,
        }
    }

    /// Whether one more token fits, without writing anything.
    pub fn check_token(&self) -> Result<(), StateError> {
        if self.tokens >= self.max_tokens {
            return Err(StateError::Budget("max_tokens"));
        }
        self.validate_sequence()?;
        let g = self.graph.borrow();
        self.check_row(&g, 0)?;
        if g.scope_budgets()?.max_edges < 1 {
            return Err(StateError::Budget("max_edges"));
        }
        if let Some(previous) = g.current() {
            g.room_for(0, &[(previous, 1)])?;
            if g.types
                .get(qlm_wgraph::sequence::PRECEDES)
                .is_some_and(|r| !g.edges(previous, r).is_empty())
            {
                return Err(StateError::Malformed(
                    "the append cursor already has a successor",
                ));
            }
        }
        Ok(())
    }

    /// Whether one more token and then a new sentence fit (a sentence's END), without writing
    /// anything.
    pub fn check_token_then_sentence(&self) -> Result<(), StateError> {
        self.check_token()?;
        let g = self.graph.borrow();
        g.room_for(1, &[])?;
        self.check_row(&g, self.width)
    }

    /// Room for one more node's rows beyond `pending` values, outside any region: tokens and
    /// sentences are never written inside a region (a region holds typed nodes it may discard).
    fn check_row(&self, g: &Graph, pending: usize) -> Result<(), StateError> {
        if g.open_regions() > 0 {
            return Err(StateError::Malformed(
                "a token or sentence written while a region is open",
            ));
        }
        let b = g.scope_budgets()?;
        let used = g.dense_values().saturating_add(pending);
        if used.saturating_add(self.width) > b.max_dense_values {
            return Err(StateError::Budget("max_dense_values"));
        }
        Ok(())
    }

    /// Writes token `tok`'s rows (or START's, `tok = m.start()`) on node `n`.
    fn write_rows(&self, g: &mut Graph, m: &Model, n: NodeId, tok: usize) {
        for (t, v) in self.token_rows(m, tok) {
            g.set_dense(n, t, &v).expect("room checked");
        }
    }

    /// The rows of a node that are functions of its token alone (the model's tables: its address vector, value row,
    /// embedding row and further heads' value rows), by dense type: what a node is given when its token is taken, and
    /// what a Token edit writes for the new token (`crate::compose::edit_request`). The context's rows (roles,
    /// first-pass states) are not among them.
    pub(crate) fn token_rows(&self, m: &Model, tok: usize) -> Vec<(TypeId, Vec<f64>)> {
        let r = &self.rows;
        // START reads each table's last row, as the array read does ([`crate::read::read`])
        let row = |e: &crate::embed::Embeddings| match tok == m.start() {
            true => e.row(e.rows() - 1).to_vec(),
            false => e.row(tok).to_vec(),
        };
        let mut out = vec![
            (r.key, m.address.vector(tok).to_vec()),
            (r.value, row(m.value_table())),
        ];
        if let Some(t) = r.embed {
            out.push((t, row(&m.embed)));
        }
        for (h, &t) in m.heads.iter().zip(&r.heads) {
            out.push((t, row(&h.values)));
        }
        out
    }

    /// Begins a sentence: a Sentence node carrying START's rows. Refused (nothing written)
    /// beyond the budgets or inside an open region.
    pub fn begin_sentence(&mut self, m: &Model) -> Result<NodeId, StateError> {
        let mut g = self.graph.borrow_mut();
        g.room_for(1, &[])?;
        self.check_row(&g, 0)?;
        let n = g.add_node(
            NodeKind::Sentence,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "block.sentence".into(),
            },
        )?;
        self.write_rows(&mut g, m, n, m.start());
        self.sentence = n;
        self.len = 0;
        self.projected_words.take();
        Ok(n)
    }

    /// Writes token `tok` as the next Token node of the current sentence, with its position and
    /// its rows. Refused (nothing written) beyond the token or dense budgets, or inside an open
    /// region.
    pub fn push(&mut self, m: &Model, tok: usize) -> Result<NodeId, StateError> {
        Ok(self.append(m, tok)?.without_text())
    }

    pub(crate) fn append(&mut self, m: &Model, tok: usize) -> Result<Appended, StateError> {
        self.check_token()?;
        let previous = self.graph.borrow().current();
        let proven = self.private_order.replace(false);
        let node = push(&self.graph, tok, Some((self.sentence, self.len)), |g, n| {
            self.write_rows(g, m, n, tok)
        });
        if proven && self.follows(&self.graph.borrow(), node.node(), previous) {
            self.private_order.set(true);
            if let Some(words) = self.projected_words.get_mut() {
                words.push(tok);
            }
        } else {
            self.projected_words.take();
        }
        self.len += 1;
        self.tokens += 1;
        Ok(node)
    }
}

/// A single in-flight append. Only the enclosing push has the text
/// policy. Finish it after the story has written origin and END, so a
/// new Form never moves a sentence node or its provenance on replay.
#[must_use]
pub(crate) struct Appended {
    graph: SharedGraph,
    node: NodeId,
}

impl Appended {
    pub(crate) fn node(&self) -> NodeId {
        self.node
    }

    pub(crate) fn finish(
        self,
        text: Option<(
            &crate::lexical::Lexicon,
            Option<&str>,
            crate::lexical::FormLimits,
        )>,
    ) -> Result<NodeId, String> {
        use crate::lexical::{self, FormlessCause};
        let mut g = self.graph.borrow_mut();
        let token = self.node;
        let writes = match text {
            None => lexical::formless_writes(token, FormlessCause::NoTextPolicy),
            Some((lexicon, surface, limits)) => {
                let id = g
                    .token(token)
                    .and_then(|i| u32::try_from(i).ok())
                    .ok_or("missing lexical token")?;
                let identity = match surface {
                    Some(word) => lexicon.of_surface(word),
                    None => lexicon.of_id(id),
                };
                match identity {
                    Ok(i) => lexical::occurrence_writes(&g, token, &i, limits)
                        .map_err(|e| e.to_string())?,
                    Err(e) => lexical::formless_writes(
                        token,
                        FormlessCause::try_from(e).map_err(|fault| fault.to_string())?,
                    ),
                }
            }
        };
        crate::cycle::write_occurrence_lists(&mut g, &[writes]).map_err(|e| e.to_string())?;
        Ok(token)
    }

    // A scalar attribute on the newly appended token needs no node,
    // edge or dense reservation. The enclosing push preflighted scope.
    pub(crate) fn without_text(self) -> NodeId {
        self.finish(None).expect("preflighted Token attribute")
    }
}

/// The only Token append. Block and document preflight their respective
/// cursors and budgets. The optional membership carries the sentence
/// position. Row writes must precede sequence edges.
pub(crate) fn push(
    graph: &SharedGraph,
    tok: usize,
    membership: Option<(NodeId, usize)>,
    rows: impl FnOnce(&mut Graph, NodeId),
) -> Appended {
    let mut g = graph.borrow_mut();
    let previous = g.current();
    g.add(tok as Token);
    let node = g.current().expect("just added");
    rows(&mut g, node);
    crate::cycle::write_sequence(&mut g, node, previous, membership)
        .expect("preflighted sequence writes");
    Appended {
        graph: graph.clone(),
        node,
    }
}

/// The first-pass states of a sentence on its token graph ([`TokenGraph::first_rows`]): positions `0..count`
/// from their nodes' [`FIRST`] rows, and the position being read (if appended) held here.
pub(crate) struct GraphFirst<'a> {
    tg: &'a TokenGraph,
    g: &'a Graph,
    order: std::borrow::Cow<'a, [NodeId]>,
    current: Option<Vec<f64>>,
}

impl crate::heads::FirstPassRows for GraphFirst<'_> {
    fn count(&self) -> usize {
        self.order.len() + usize::from(self.current.is_some())
    }
    fn row(&self, pos: usize) -> &[f64] {
        if pos == self.order.len() {
            return self.current.as_deref().expect("the position's own state");
        }
        let t = self
            .tg
            .rows
            .first
            .expect("a graph keeping first-pass states");
        let n = match pos {
            0 => self.tg.sentence,
            p => self.order[p - 1],
        };
        self.g
            .dense(n, t)
            .expect("a first-pass state on each earlier position's node")
    }
}

impl crate::heads::FirstPassStore for GraphFirst<'_> {
    fn push_state(&mut self, s: Vec<f64>) {
        assert!(self.current.is_none(), "one state per position");
        self.current = Some(s);
    }
}
