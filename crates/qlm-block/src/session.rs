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
//!
//! Every prefix has a bounded token graph. The route and inspection use its Token nodes.

mod batch;
mod inspect;
pub(crate) use batch::Position;

pub use inspect::{Addressed, InspectedCandidate, Inspection};

use crate::maths::logsumexp;
use crate::model::Model;
use crate::read_parts::ReadParts;
use crate::route::{Policy, Route};
use crate::state::StateError;
use crate::token_graph::{Appended, Reads, TokenGraph};
use std::ops::Deref;

/// `M` is how the session holds its model: a borrow (`&Model`, the usual case) or a shared owner
/// (`Arc<Model>`, for a session that outlives the caller's borrow, as in the Python bindings).
pub struct Session<M: Deref<Target = Model>> {
    model: M,
    policy: Policy,
    /// Per appended position: its route and the log-probability of the token appended there,
    /// or `None` where the token was appended unscored ([`Session::push_unscored`]).
    history: Vec<Option<(Route, f64)>>,
    /// A projection of one revision, never a substitute for the current graph.
    pending: std::cell::RefCell<Option<Prediction>>,
    prefix: TokenGraph,
}

struct Prediction {
    revision: u64,
    logits: Vec<f64>,
    route: Route,
    input: Vec<f64>,
}

impl<M: Deref<Target = Model>> Session<M> {
    /// A sentence with a caller-supplied upper bound on appended tokens. The policy is a threshold or a matched one.
    pub fn new(model: M, policy: Policy, max_tokens: usize) -> Result<Self, String> {
        let graph = TokenGraph::new(&model, max_tokens).map_err(|e| format!("{e:?}"))?;
        Self::start(model, policy, graph)
    }

    /// Drops everything taken and begins again on a new token graph of its own, under the same model and policy.
    pub(crate) fn restart(&mut self, max_tokens: usize) {
        self.prefix = TokenGraph::new(&self.model, max_tokens).expect("accepted at the start");
        self.history.clear();
        *self.pending.get_mut() = None;
    }

    pub(crate) fn policy(&self) -> &Policy {
        &self.policy
    }

    pub(crate) fn on_tokens(model: M, policy: Policy, graph: TokenGraph) -> Result<Self, String> {
        debug_assert!(graph.is_empty());
        Self::start(model, policy, graph)
    }

    fn start(model: M, policy: Policy, prefix: TokenGraph) -> Result<Self, String> {
        if matches!(policy, Policy::Explicit(_)) {
            return Err("explicit routes cover a whole sentence; a session needs a threshold or matched policy".into());
        }
        Ok(Self {
            model,
            policy,
            history: Vec::new(),
            pending: Default::default(),
            prefix,
        })
    }

    /// The working graph of the sentence's tokens.
    pub fn token_graph(&self) -> &TokenGraph {
        &self.prefix
    }

    /// Transfer ownership without leaving a live session detached from its graph.
    pub fn into_token_graph(self) -> TokenGraph {
        self.prefix
    }

    /// END belongs to the closing sentence. Admission and origin
    /// recording must see it before the next sentence begins.
    pub(crate) fn append_end(&mut self, tok: usize) -> Appended {
        (self.prefix.append(&self.model, tok)).expect("within the story's limit")
    }

    pub(crate) fn begin_sentence(&mut self) {
        (self.prefix.begin_sentence(&self.model)).expect("within the story's limit");
        self.history.clear();
        self.pending.get_mut().take();
    }

    /// The route at the next position.
    fn route(&self) -> Route {
        (self.model.route_on_graph(&self.prefix, &self.policy))
            .expect("a session's token graph is well formed")
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The current sentence's words, read from its Token nodes at each call.
    pub fn tokens(&self) -> Vec<usize> {
        self.prefix.sentence_tokens()
    }

    pub(crate) fn with_reads<T>(&self, f: impl FnOnce(Reads<'_>) -> T) -> T {
        self.prefix.with_reads(f)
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
        let revision = self.prefix.graph_ref().mutation_revision();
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
        self.finished_position(route, parts)
    }

    pub(crate) fn finished_position(
        &self,
        route: &Route,
        mut parts: Option<&mut ReadParts>,
    ) -> Position {
        let p = self.position(route, parts.as_deref_mut());
        self.model.finish_recorded(&p.x, parts);
        p
    }

    /// Compute the position once.
    pub(crate) fn position(&self, route: &Route, parts: Option<&mut ReadParts>) -> Position {
        let m = &self.model;
        self.prefix.with_reads(|reads| {
            let mut x = Vec::with_capacity(m.width());
            let (read, activation, output) = m.position_from(reads, route, &mut x, parts);
            Position {
                x,
                read,
                activation,
                output,
            }
        })
    }

    /// The readout input at the next position: the state the readout multiplies (the position's state row), so that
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
    /// nothing changed, when the token graph is full or the token is out of range.
    pub fn try_push(&mut self, tok: usize) -> Result<f64, StateError> {
        if tok > self.model.v {
            return Err(StateError::Malformed("a token out of range"));
        }
        self.check_token()?;
        let (z, route) = self.next_logits();
        let lp = z[tok] - logsumexp(&z);
        self.pending.borrow_mut().take();
        self.take(tok).without_text();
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
        self.append_unscored(tok)?.without_text();
        Ok(())
    }

    pub(crate) fn append_unscored(&mut self, tok: usize) -> Result<Appended, StateError> {
        if tok > self.model.v {
            return Err(StateError::Malformed("a token out of range"));
        }
        self.check_token()?;
        self.pending.borrow_mut().take();
        let node = self.take(tok);
        self.history.push(None);
        Ok(node)
    }

    /// Whether a token can be appended: room on the token graph.
    pub(crate) fn check_token(&self) -> Result<(), StateError> {
        self.prefix.check_token()
    }

    /// Append the occurrence.
    fn take(&mut self, tok: usize) -> Appended {
        (self.prefix.append(&self.model, tok)).expect("room checked")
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
