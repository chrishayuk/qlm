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
//! Every prefix has a bounded token graph. The route, role filters,
//! first-pass rows and inspection use its Token nodes. Tests retain
//! the pre-migration array store as an independent parity reference.

mod batch;
mod inspect;
pub(crate) use batch::Position;

pub use inspect::{Addressed, InspectedCandidate, Inspection};

use crate::model::Model;
use crate::read_parts::ReadParts;
use crate::role::RoleFilter;
use crate::route::{Policy, Route};
use crate::token_graph::{Appended, ReadPath, Reads, Table, TokenGraph};
use qlm_wgraph::linalg::logsumexp;
use qlm_wgraph::StateError;
use std::ops::Deref;

/// `M` is how the session holds its model: a borrow (`&Model`, the usual case) or a shared owner
/// (`Arc<Model>`, for a session that outlives the caller's borrow, as in the Python bindings).
pub struct Session<M: Deref<Target = Model>> {
    model: M,
    policy: Policy,
    /// Derived index of the sentence’s Token nodes. See [`Session::tokens`].
    tokens: Vec<usize>,
    /// Per appended position: its route and the log-probability of the token appended there,
    /// or `None` where the token was appended unscored ([`Session::push_unscored`]).
    history: Vec<Option<(Route, f64)>>,
    /// A projection of one revision, never a substitute for the current graph.
    pending: std::cell::RefCell<Option<Prediction>>,
    /// The story read's candidates for this sentence ([`crate::story::StoryRead`]); `None` for a
    /// sentence on its own.
    story: Option<crate::story::StoryContext>,
    prefix: Prefix,
}

struct Prediction {
    revision: u64,
    logits: Vec<f64>,
    route: Route,
    input: Vec<f64>,
}

enum Prefix {
    Graph(TokenGraph),
    #[cfg(feature = "reconstruct-fault")]
    Array {
        roles: Vec<RoleFilter>,
        first: std::cell::RefCell<Vec<Vec<f64>>>,
    },
}

impl<M: Deref<Target = Model>> Session<M> {
    /// A sentence with a caller-supplied upper bound on appended tokens.
    pub fn new(model: M, policy: Policy, max_tokens: usize) -> Result<Self, String> {
        Self::on_path(model, policy, ReadPath::Graph { max_tokens })
    }

    /// Incremental reads require a threshold or matched policy.
    pub fn on_path(model: M, policy: Policy, path: ReadPath) -> Result<Self, String> {
        let prefix = match path {
            #[cfg(feature = "reconstruct-fault")]
            ReadPath::Array => Prefix::Array {
                roles: model.role_filters(),
                first: Default::default(),
            },
            ReadPath::Graph { max_tokens } => {
                Prefix::Graph(TokenGraph::new(&model, max_tokens).map_err(|e| format!("{e:?}"))?)
            }
        };
        Self::start(model, policy, prefix)
    }

    pub(crate) fn on_tokens(model: M, policy: Policy, graph: TokenGraph) -> Result<Self, String> {
        debug_assert!(graph.is_empty());
        Self::start(model, policy, Prefix::Graph(graph))
    }

    fn start(model: M, policy: Policy, prefix: Prefix) -> Result<Self, String> {
        if matches!(policy, Policy::Explicit(_)) {
            return Err("explicit routes cover a whole sentence; a session needs a threshold or matched policy".into());
        }
        Ok(Self {
            model,
            policy,
            tokens: Vec::new(),
            history: Vec::new(),
            pending: Default::default(),
            story: None,
            prefix,
        })
    }

    /// The read path in use.
    pub fn read_path(&self) -> ReadPath {
        match &self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { .. } => ReadPath::Array,
            Prefix::Graph(g) => ReadPath::Graph {
                max_tokens: g.max_tokens(),
            },
        }
    }

    /// Only the test reference has no Token nodes.
    pub fn token_graph(&self) -> Option<&TokenGraph> {
        match &self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { .. } => None,
            Prefix::Graph(g) => Some(g),
        }
    }

    /// Transfer ownership without leaving a live session detached from its graph.
    pub fn into_token_graph(self) -> Option<TokenGraph> {
        match self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { .. } => None,
            Prefix::Graph(g) => Some(g),
        }
    }

    /// END belongs to the closing sentence. Admission and origin
    /// recording must see it before the next sentence begins.
    pub(crate) fn append_end(&mut self, tok: usize) -> Option<Appended> {
        match &mut self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { .. } => None,
            Prefix::Graph(g) => Some(
                g.append(&self.model, tok)
                    .expect("within the story's limit"),
            ),
        }
    }

    pub(crate) fn begin_sentence(&mut self) {
        match &mut self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { roles, first } => {
                *roles = self.model.role_filters();
                first.get_mut().clear();
            }
            Prefix::Graph(g) => {
                g.begin_sentence(&self.model)
                    .expect("within the story's limit");
            }
        }
        self.tokens.clear();
        self.history.clear();
        self.pending.get_mut().take();
        self.story = None;
    }

    pub(crate) fn set_story_context(&mut self, story: Option<crate::story::StoryContext>) {
        self.pending.get_mut().take();
        self.story = story;
    }

    /// The route at the next position, on the session's read path.
    fn route(&self) -> Route {
        match &self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { .. } => {
                self.model
                    .route_at(&self.tokens, self.tokens.len(), &self.policy)
            }
            Prefix::Graph(g) => (self.model.route_on_graph(g, &self.policy))
                .expect("a session's token graph is well formed"),
        }
    }

    /// The same (empty) session for a sentence inside a story: every position also reads the
    /// story read's candidates `story` ([`Model::story_context`]).
    pub fn in_story(mut self, story: Option<crate::story::StoryContext>) -> Self {
        assert!(self.tokens().is_empty(), "set before the sentence begins");
        self.pending.get_mut().take();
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
    pub(crate) fn filters(&self) -> std::borrow::Cow<'_, [RoleFilter]> {
        match &self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { roles, .. } => std::borrow::Cow::Borrowed(roles),
            Prefix::Graph(tg) => std::borrow::Cow::Owned(tg.role_filters(&self.model)),
        }
    }

    /// The appended tokens. On the graph path the sentence's Token nodes are authoritative: the session's own list
    /// is a derived index of their ids (extended on push), used only while every word matches the directed order,
    /// else rebuilt by walking the nodes; debug builds check it against the full walk on every call.
    pub fn tokens(&self) -> std::borrow::Cow<'_, [usize]> {
        match &self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { .. } => std::borrow::Cow::Borrowed(&self.tokens),
            Prefix::Graph(tg) if tg.private_prefix(self.tokens.len()) => {
                std::borrow::Cow::Borrowed(&self.tokens)
            }
            Prefix::Graph(tg) if tg.sentence_matches(&self.tokens) => {
                debug_assert_eq!(
                    self.tokens,
                    tg.sentence_tokens(),
                    "the derived token index equals the Token nodes"
                );
                std::borrow::Cow::Borrowed(&self.tokens)
            }
            Prefix::Graph(tg) => std::borrow::Cow::Owned(tg.sentence_tokens()),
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

    // The graph may change under a fixed prefix length. The local write
    // detector also covers successor, membership and dense row edits.
    // Graph replacement consumes the session. No revision crosses graphs.
    fn prediction(&self) -> std::cell::Ref<'_, Prediction> {
        let revision = self
            .token_graph()
            .map_or(0, |tg| tg.graph_ref().mutation_revision());
        if self
            .pending
            .borrow()
            .as_ref()
            .is_none_or(|p| p.revision != revision)
        {
            let route = self.route();
            let input = self.position_state(&route, None).x;
            let logits = self.model.readout.logits(&input, 1);
            *self.pending.borrow_mut() = Some(Prediction {
                revision,
                logits,
                route,
                input,
            });
        }
        std::cell::Ref::map(self.pending.borrow(), |p| {
            p.as_ref().expect("computed above")
        })
    }

    /// The logits for the next token given the prefix, and the route used.
    pub fn next_logits(&self) -> (Vec<f64>, Route) {
        let p = self.prediction();
        (p.logits.clone(), p.route.clone())
    }

    fn position_state(&self, route: &Route, parts: Option<&mut ReadParts>) -> Position {
        self.finished_position(route, self.story.as_ref(), false, parts)
    }

    pub(crate) fn finished_position(
        &self,
        route: &Route,
        story: Option<&crate::story::StoryContext>,
        keep_first: bool,
        mut parts: Option<&mut ReadParts>,
    ) -> Position {
        let mut p = self.position(
            route,
            keep_first || (story.is_some() && self.model.story_read.is_some()),
            parts.as_deref_mut(),
        );
        self.model.finish_recorded(&mut p.x, &p.first, story, parts);
        p
    }

    /// Compute the position once, retaining the first pass when a consumer
    /// (including the next graph append) needs it.
    pub(crate) fn position(
        &self,
        route: &Route,
        want_first: bool,
        mut parts: Option<&mut ReadParts>,
    ) -> Position {
        let seq = self.tokens();
        let t = seq.len();
        let m = &self.model;
        let filters = self.filters();
        let mut position = |reads, first: &mut dyn crate::heads::FirstPassStore| {
            let mut x = Vec::with_capacity(m.width());
            let (read, activation, output) = m.position_from(
                reads,
                &seq,
                t,
                route,
                &filters,
                first,
                &mut x,
                parts.as_deref_mut(),
            );
            let first = if want_first || (parts.is_some() && m.second_pass()) {
                m.first_pass_at_from(reads, &seq, t, route, &read, &x, first)
            } else {
                Vec::new()
            };
            Position {
                x,
                first,
                read,
                activation,
                output,
            }
        };
        match &self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { first, .. } => {
                let mut first = first.borrow_mut();
                let p = position(Reads::Array, &mut *first);
                first.truncate(t);
                p
            }
            Prefix::Graph(tg) => {
                let g = tg.graph_ref();
                position(Reads::Graph { tg, g: &g }, &mut tg.first_rows(&g))
            }
        }
    }

    /// The readout input at the next position: the state the readout multiplies (the position's state row
    /// with the story read added and the interaction block applied), so that
    /// `readout.logits(next_state())` equals [`Session::next_logits`]. It is computed with, and cached
    /// beside, the next position's logits.
    pub fn next_state(&self) -> Vec<f64> {
        self.prediction().input.clone()
    }

    /// The next-token log-probabilities (over words and END).
    pub fn next_log_probs(&self) -> Vec<f64> {
        let (mut z, _) = self.next_logits();
        crate::cycle::selection::normalise_log(&mut z);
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
        if let Some(node) = self.take(tok) {
            node.without_text();
        }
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
        if let Some(node) = self.append_unscored(tok)? {
            node.without_text();
        }
        Ok(())
    }

    pub(crate) fn append_unscored(&mut self, tok: usize) -> Result<Option<Appended>, StateError> {
        if tok > self.model.v {
            return Err(StateError::Malformed("a token out of range"));
        }
        self.check_token(tok)?;
        self.pending.borrow_mut().take();
        if self.model.second_pass() {
            let route = self.route();
            self.keep_first_pass(&route);
        }
        let node = self.take(tok);
        self.history.push(None);
        Ok(node)
    }

    fn check_room(&self) -> Result<(), StateError> {
        self.token_graph().map_or(Ok(()), TokenGraph::check_token)
    }

    /// Whether `tok` can be appended: room on the token graph (graph path), and every role filter
    /// can read it ([`crate::role::Role::reads`]). A token no predicted role state emits would make
    /// the filter's posterior 0/0, so it is refused (`StateError::Weight`), with nothing changed.
    pub(crate) fn check_token(&self, tok: usize) -> Result<(), StateError> {
        self.check_room()?;
        let read = self.model.roles_read(&self.filters(), tok);
        if read {
            Ok(())
        } else {
            Err(StateError::Weight)
        }
    }

    /// Records a taken token: the role filters, the token array and, on the graph path, its
    /// Token node.
    fn take(&mut self, tok: usize) -> Option<Appended> {
        match &mut self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { roles, .. } => {
                self.model.advance_roles(roles, tok);
                self.tokens.push(tok);
                None
            }
            // the filters advance from the last node's rows and are written on the new one
            Prefix::Graph(g) => {
                let mut fs = g.role_filters(&self.model);
                self.model.advance_roles(&mut fs, tok);
                let n = g.append(&self.model, tok).expect("room checked");
                g.set_role_filters(n.node(), &fs).expect("room checked");
                // the derived index of the Token nodes' ids ([`Session::tokens`])
                self.tokens.push(tok);
                Some(n)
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
        let state = |reads| {
            let primary = m.read_from(reads, Table::Values, &seq, route);
            m.first_pass_state(reads, &seq, route, &cols, &primary)
        };
        match &self.prefix {
            #[cfg(feature = "reconstruct-fault")]
            Prefix::Array { first, .. } => first.borrow_mut().push(state(Reads::Array)),
            Prefix::Graph(tg) => {
                let s = state(Reads::Graph {
                    tg,
                    g: &tg.graph_ref(),
                });
                tg.set_first(&s).expect("room checked");
            }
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
