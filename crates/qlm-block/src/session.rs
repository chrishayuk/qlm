//! **Incremental execution.** A [`Session`] holds a growing prefix and computes only the new
//! position when a token is appended: the cost of a step is that position's addressing (linear
//! in the prefix), read, transform and decode, never a re-run of the prefix.
//!
//! In FBLOCK a position's state depends only on the tokens before it (it reads input embeddings
//! of earlier nodes, not their computed states), so the prefix's tokens are the whole cache.
//! Every step runs the same per-position code path as [`crate::Model::run`], so a session's
//! predictions equal full-prefix execution (checked bit for bit in the contract tests).
//!
//! A session predicts within one sentence (END ends it), as the model is sentence-level.
//! With role blocks the session also carries their filters ([`crate::role::RoleFilter`]), started
//! at the sentence start and advanced one token per append: the same steps as a full run. The
//! role columns themselves are formed in the shared per-position code path (an attended block
//! from the position's route), so they are identical too.
//!
//! **Read path.** On [`ReadPath::Graph`] the session also writes every token it takes into a
//! token graph ([`TokenGraph`]: Token nodes with their positions, addressing and value rows),
//! addresses the attention over those nodes ([`Model::route_on_graph`]) and takes its reads'
//! value rows from them; on [`ReadPath::Array`] (the parity reference) it uses the token array
//! and the tables. Both give the same routes, readout inputs and logits, bit for bit.

mod inspect;

pub use inspect::{Addressed, InspectedCandidate, Inspection};

use crate::model::Model;
use crate::read_parts::ReadParts;
use crate::readout::logsumexp;
use crate::role::RoleFilter;
use crate::route::{Policy, Route};
use crate::token_graph::{ReadPath, Reads, Table, TokenGraph};
use qlm_wgraph::StateError;
use std::ops::Deref;

/// `M` is how the session holds its model: a borrow (`&Model`, the usual case) or a shared owner
/// (`Arc<Model>`, for a session that outlives the caller's borrow, as in the Python bindings).
pub struct Session<M: Deref<Target = Model>> {
    model: M,
    policy: Policy,
    /// The appended tokens, on the array path only: on the graph path they are the sentence's Token nodes.
    tokens: Vec<usize>,
    /// Per appended position: its route and the log-probability of the token appended there,
    /// or `None` where the token was appended unscored ([`Session::push_unscored`]).
    history: Vec<Option<(Route, f64)>>,
    /// The logits and route for the current prefix, computed at most once per prefix.
    /// The next position's logits, route and readout input (the vector the readout multiplies), cached until a
    /// token is pushed.
    pending: std::cell::RefCell<Option<(Vec<f64>, Route, Vec<f64>)>>,
    /// The role blocks' filters after the appended tokens (empty without role blocks), on the array path only:
    /// on the graph path they are rows on the last Token node ([`crate::token_graph::ROLE`]).
    roles: Vec<RoleFilter>,
    /// First-pass states of the appended positions ([`crate::heads`]; empty for single-read
    /// models), on the array path only: on the graph path they are rows on their nodes
    /// ([`crate::token_graph::FIRST`]).
    first: std::cell::RefCell<Vec<Vec<f64>>>,
    /// The story read's candidates for this sentence ([`crate::story::StoryRead`]); `None` for a
    /// sentence on its own.
    story: Option<crate::story::StoryContext>,
    /// The token graph the attention is addressed on ([`ReadPath::Graph`]); `None` on the array
    /// path.
    graph: Option<TokenGraph>,
}

impl<M: Deref<Target = Model>> Session<M> {
    /// A new empty prefix. `Explicit` policies hold whole-sentence routes and cannot be used
    /// incrementally.
    pub fn new(model: M, policy: Policy) -> Result<Self, String> {
        if matches!(policy, Policy::Explicit(_)) {
            return Err("explicit routes cover a whole sentence; a session needs a threshold or matched policy".into());
        }
        let roles = model.role_filters();
        Ok(Session {
            model,
            policy,
            tokens: Vec::new(),
            history: Vec::new(),
            pending: std::cell::RefCell::new(None),
            roles,
            first: std::cell::RefCell::new(Vec::new()),
            story: None,
            graph: None,
        })
    }

    /// A new empty prefix whose attention is addressed on `path`: on [`ReadPath::Graph`] over a
    /// new token graph of at most `max_tokens` tokens.
    pub fn on_path(model: M, policy: Policy, path: ReadPath) -> Result<Self, String> {
        let graph = match path {
            ReadPath::Array => None,
            ReadPath::Graph { max_tokens } => {
                Some(TokenGraph::new(&model, max_tokens).map_err(|e| format!("{e:?}"))?)
            }
        };
        Ok(Session::new(model, policy)?.with_token_graph(graph))
    }

    /// The same (empty) session addressing its attention on `graph` (whose current sentence
    /// must be empty), or on the token array (`None`).
    pub fn with_token_graph(mut self, graph: Option<TokenGraph>) -> Self {
        assert!(self.tokens().is_empty(), "set before the sentence begins");
        if let Some(g) = &graph {
            assert!(g.is_empty(), "a token graph at the start of a sentence");
        }
        self.graph = graph;
        self
    }

    /// The read path in use.
    pub fn read_path(&self) -> ReadPath {
        match &self.graph {
            None => ReadPath::Array,
            Some(g) => ReadPath::Graph {
                max_tokens: g.max_tokens(),
            },
        }
    }

    /// The token graph (graph path only).
    pub fn token_graph(&self) -> Option<&TokenGraph> {
        self.graph.as_ref()
    }

    /// Replaces the story read's candidates this sentence reads with `story`, rebuilt from the story's nodes after
    /// an edit of a completed sentence, and drops the cached next distribution (computed from the old ones, and from
    /// the Token nodes before the edit). The sentence's own rows (role filters, first-pass states) do not read the
    /// candidates: they enter only when a position is finished.
    pub(crate) fn replace_story(&mut self, story: Option<crate::story::StoryContext>) {
        self.story = story;
        self.pending.borrow_mut().take();
    }

    /// Takes the token graph out of the session (leaving it on the array path), to carry it to
    /// the next sentence.
    pub fn take_token_graph(&mut self) -> Option<TokenGraph> {
        self.pending.borrow_mut().take();
        // the derived index of the graph's ids leaves with the graph
        if self.graph.is_some() {
            self.tokens.clear();
        }
        self.graph.take()
    }

    /// The route at the next position, on the session's read path.
    fn route(&self) -> Route {
        match &self.graph {
            None => self
                .model
                .route_at(&self.tokens, self.tokens.len(), &self.policy),
            Some(g) => (self.model.route_on_graph(g, &self.policy))
                .expect("a session's token graph is well formed"),
        }
    }

    /// The same (empty) session for a sentence inside a story: every position also reads the
    /// story read's candidates `story` ([`Model::story_context`]).
    pub fn in_story(mut self, story: Option<crate::story::StoryContext>) -> Self {
        assert!(self.tokens().is_empty(), "set before the sentence begins");
        self.story = story;
        self
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The story read's candidates this sentence reads ([`Session::in_story`]).
    pub(crate) fn story_context(&self) -> Option<&crate::story::StoryContext> {
        self.story.as_ref()
    }

    /// The role blocks' inputs u after the appended tokens, one vector per block: what the next
    /// position's occurrence blocks read (static and attended blocks keep no filter state, so
    /// theirs are empty).
    pub fn role_state(&self) -> Vec<Vec<f64>> {
        self.filters()
            .iter()
            .map(|f| f.posterior().to_vec())
            .collect()
    }

    /// The role blocks' filters after the appended tokens: on the graph path read from the last Token node.
    fn filters(&self) -> std::borrow::Cow<'_, [RoleFilter]> {
        match &self.graph {
            None => std::borrow::Cow::Borrowed(&self.roles),
            Some(tg) => std::borrow::Cow::Owned(tg.role_filters(&self.model)),
        }
    }

    /// The appended tokens. On the graph path the sentence's Token nodes are authoritative: the session's own list
    /// is a derived index of their ids (extended on push), used only while it matches them by number and last id,
    /// else rebuilt by walking the nodes; debug builds check it against the full walk on every call.
    pub fn tokens(&self) -> std::borrow::Cow<'_, [usize]> {
        match &self.graph {
            None => std::borrow::Cow::Borrowed(&self.tokens),
            Some(tg) if tg.sentence_matches(&self.tokens) => {
                debug_assert_eq!(
                    self.tokens,
                    tg.sentence_tokens(),
                    "the derived token index equals the Token nodes"
                );
                std::borrow::Cow::Borrowed(&self.tokens)
            }
            Some(tg) => std::borrow::Cow::Owned(tg.sentence_tokens()),
        }
    }

    pub fn history(&self) -> &[Option<(Route, f64)>] {
        &self.history
    }

    /// The summed log-probability (nats) of the appended tokens, or `None` if any was appended
    /// unscored: a partially scored session never reports a loss.
    pub fn total_logp(&self) -> Option<f64> {
        self.history
            .iter()
            .map(|h| h.as_ref().map(|(_, lp)| *lp))
            .sum()
    }

    /// Positions appended unscored.
    pub fn unscored(&self) -> usize {
        self.history.iter().filter(|h| h.is_none()).count()
    }

    /// The logits for the next token given the prefix, and the route used.
    pub fn next_logits(&self) -> (Vec<f64>, Route) {
        if let Some((z, r, _)) = self.pending.borrow().as_ref() {
            return (z.clone(), r.clone());
        }
        let route = self.route();
        let (x, _) = self.position_state(&route, None);
        let out = (self.model.readout.logits(&x, 1), route);
        *self.pending.borrow_mut() = Some((out.0.clone(), out.1.clone(), x));
        out
    }

    /// The next position's finished state through `route`, and its first-pass state (empty where
    /// no story read needs it); its reads recorded in `parts` if given.
    fn position_state(
        &self,
        route: &Route,
        mut parts: Option<&mut ReadParts>,
    ) -> (Vec<f64>, Vec<f64>) {
        let seq = self.tokens();
        let t = seq.len();
        let mut x = Vec::with_capacity(self.model.width());
        let shared = self.graph.as_ref().map(|tg| (tg, tg.graph()));
        let borrowed = shared.as_ref().map(|(tg, g)| (*tg, g.borrow()));
        let (m, story) = (&self.model, self.story.as_ref());
        let wants_s1 = story.is_some() && m.story_read.is_some();
        let filters = self.filters();
        let (tokens, roles) = (&seq[..], &filters[..]);
        let s1 = match &borrowed {
            // the array path (the parity reference): earlier states in the session's array; the position's own
            // state is kept only once its token is appended
            None => {
                let mut first = self.first.borrow_mut();
                let (rt, _, _) = m.position_from(
                    Reads::Array,
                    tokens,
                    t,
                    route,
                    roles,
                    &mut *first,
                    &mut x,
                    parts.as_deref_mut(),
                );
                let s1 = match wants_s1 {
                    true => m.first_pass_at_from(Reads::Array, tokens, t, route, &rt, &x, &*first),
                    false => Vec::new(),
                };
                first.truncate(t);
                s1
            }
            // the graph path: earlier states are rows on their nodes; the position's own is written when its
            // token is taken ([`Session::keep_first_pass`])
            Some((tg, g)) => {
                let reads = Reads::Graph { tg, g };
                let mut first = tg.first_rows(g);
                let (rt, _, _) = m.position_from(
                    reads,
                    tokens,
                    t,
                    route,
                    roles,
                    &mut first,
                    &mut x,
                    parts.as_deref_mut(),
                );
                match wants_s1 {
                    true => m.first_pass_at_from(reads, tokens, t, route, &rt, &x, &first),
                    false => Vec::new(),
                }
            }
        };
        drop(borrowed);
        m.finish_recorded(&mut x, &s1, story, parts);
        (x, s1)
    }

    /// The readout input at the next position: the state the readout multiplies (the position's state row
    /// with the story read added and the interaction block applied), so that
    /// `readout.logits(next_state())` equals [`Session::next_logits`]. It is computed with, and cached
    /// beside, the next position's logits.
    pub fn next_state(&self) -> Vec<f64> {
        if self.pending.borrow().is_none() {
            self.next_logits();
        }
        let p = self.pending.borrow();
        p.as_ref().expect("cached by next_logits").2.clone()
    }

    /// The next-token log-probabilities (over words and END).
    pub fn next_log_probs(&self) -> Vec<f64> {
        let (mut z, _) = self.next_logits();
        let s = logsumexp(&z);
        z.iter_mut().for_each(|x| *x -= s);
        z
    }

    /// Append a token; returns its log-probability given the prefix before it. Panics where
    /// [`Session::try_push`] refuses.
    pub fn push(&mut self, tok: usize) -> f64 {
        self.try_push(tok)
            .unwrap_or_else(|e| panic!("the token graph refused token {tok}: {e:?}"))
    }

    /// Append a token; returns its log-probability given the prefix before it. Refused, with
    /// nothing changed, when the token graph is full (graph path) or the token is out of range.
    pub fn try_push(&mut self, tok: usize) -> Result<f64, StateError> {
        if tok > self.model.v {
            return Err(StateError::Malformed("a token out of range"));
        }
        self.check_token(tok)?;
        let (z, route) = self.next_logits();
        let lp = z[tok] - logsumexp(&z);
        self.pending.borrow_mut().take();
        self.keep_first_pass(&route);
        self.take(tok);
        self.history.push(Some((route, lp)));
        Ok(lp)
    }

    /// Append a token without computing its probability (to build a long context cheaply).
    /// Panics where [`Session::try_push_unscored`] refuses.
    pub fn push_unscored(&mut self, tok: usize) {
        self.try_push_unscored(tok)
            .unwrap_or_else(|e| panic!("the token graph refused token {tok}: {e:?}"))
    }

    /// As [`Session::try_push`], without computing the token's probability.
    pub fn try_push_unscored(&mut self, tok: usize) -> Result<(), StateError> {
        if tok > self.model.v {
            return Err(StateError::Malformed("a token out of range"));
        }
        self.check_token(tok)?;
        self.pending.borrow_mut().take();
        if self.model.second_pass() {
            let route = self.route();
            self.keep_first_pass(&route);
        }
        self.take(tok);
        self.history.push(None);
        Ok(())
    }

    fn check_room(&self) -> Result<(), StateError> {
        self.graph.as_ref().map_or(Ok(()), TokenGraph::check_token)
    }

    /// Whether `tok` can be appended: room on the token graph (graph path), and every role filter
    /// can read it ([`crate::role::Role::reads`]). A token no predicted role state emits would make
    /// the filter's posterior 0/0, so it is refused (`StateError::Weight`), with nothing changed.
    pub(crate) fn check_token(&self, tok: usize) -> Result<(), StateError> {
        self.check_room()?;
        let read = match &self.graph {
            None => self.model.roles_read(&self.roles, tok),
            Some(g) => self.model.roles_read(&g.role_filters(&self.model), tok),
        };
        if read {
            Ok(())
        } else {
            Err(StateError::Weight)
        }
    }

    /// Records a taken token: the role filters, the token array and, on the graph path, its
    /// Token node.
    fn take(&mut self, tok: usize) {
        match &mut self.graph {
            None => {
                self.model.advance_roles(&mut self.roles, tok);
                self.tokens.push(tok);
            }
            // the filters advance from the last node's rows and are written on the new one
            Some(g) => {
                let mut fs = g.role_filters(&self.model);
                self.model.advance_roles(&mut fs, tok);
                let n = g.push(&self.model, tok).expect("room checked");
                g.set_role_filters(n, &fs).expect("room checked");
                // the derived index of the Token nodes' ids ([`Session::tokens`])
                self.tokens.push(tok);
            }
        }
    }

    /// Records the current position's first-pass state (before its token is appended).
    fn keep_first_pass(&mut self, route: &Route) {
        if !self.model.second_pass() {
            return;
        }
        let seq = self.tokens();
        let t = seq.len();
        let m = &self.model;
        let cols = m.role_columns(&self.filters(), &seq, t, route);
        let shared = self.graph.as_ref().map(|tg| (tg, tg.graph()));
        let borrowed = shared.as_ref().map(|(tg, g)| (*tg, g.borrow()));
        let reads = match &borrowed {
            None => Reads::Array,
            Some((tg, g)) => Reads::Graph { tg, g },
        };
        let primary = m.read_from(reads, Table::Values, &seq, route);
        let s = m.first_pass_state(reads, &seq, route, &cols, &primary);
        drop(borrowed);
        match &self.graph {
            // on its node, the token graph's authority: the room was checked with the token's
            Some(tg) => tg.set_first(&s).expect("room checked"),
            None => self.first.get_mut().push(s),
        }
    }

    /// The next logits recomputed (bypassing the per-prefix cache), for benchmarks.
    pub fn next_logits_uncached(&self) -> Vec<f64> {
        self.pending.borrow_mut().take();
        self.next_logits().0
    }

    /// Sample the next token from the model's distribution with a uniform draw u in [0, 1).
    pub fn sample(&self, u: f64) -> usize {
        crate::sample::inverse_cdf(&self.next_log_probs(), u)
    }
}
