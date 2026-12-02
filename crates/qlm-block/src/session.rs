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
//! With a role block the session also carries the role filter ([`crate::role::RoleFilter`]),
//! started at the sentence start and advanced one token per append: the same steps as a full
//! run, so the role columns are identical too.

use crate::model::Model;
use crate::readout::logsumexp;
use crate::role::RoleFilter;
use crate::route::{Policy, Route};

pub struct Session<'m> {
    model: &'m Model,
    policy: Policy,
    tokens: Vec<usize>,
    /// Per appended position: its route and the log-probability of the token appended there,
    /// or `None` where the token was appended unscored ([`Session::push_unscored`]).
    history: Vec<Option<(Route, f64)>>,
    /// The logits and route for the current prefix, computed at most once per prefix.
    pending: std::cell::RefCell<Option<(Vec<f64>, Route)>>,
    /// The role filter after the appended tokens (models with a role block).
    role: Option<RoleFilter>,
}

impl<'m> Session<'m> {
    /// A new empty prefix. `Explicit` policies hold whole-sentence routes and cannot be used
    /// incrementally.
    pub fn new(model: &'m Model, policy: Policy) -> Result<Self, String> {
        if matches!(policy, Policy::Explicit(_)) {
            return Err("explicit routes cover a whole sentence; a session needs a threshold or matched policy".into());
        }
        Ok(Session {
            model,
            policy,
            tokens: Vec::new(),
            history: Vec::new(),
            pending: std::cell::RefCell::new(None),
            role: model.role_filter(),
        })
    }

    pub fn tokens(&self) -> &[usize] {
        &self.tokens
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
        if let Some(p) = self.pending.borrow().as_ref() {
            return p.clone();
        }
        let t = self.tokens.len();
        let route = self.model.route_at(&self.tokens, t, &self.policy);
        let mut x = Vec::with_capacity(self.model.width());
        let g = match (&self.model.role, &self.role) {
            (Some(r), Some(f)) => r.feature(
                f,
                if t == 0 {
                    self.model.start()
                } else {
                    self.tokens[t - 1]
                },
            ),
            _ => Vec::new(),
        };
        self.model.position(&self.tokens, t, &route, &g, &mut x);
        let out = (self.model.readout.logits(&x, 1), route);
        *self.pending.borrow_mut() = Some(out.clone());
        out
    }

    /// The next-token log-probabilities (over words and END).
    pub fn next_log_probs(&self) -> Vec<f64> {
        let (mut z, _) = self.next_logits();
        let s = logsumexp(&z);
        z.iter_mut().for_each(|x| *x -= s);
        z
    }

    /// Append a token; returns its log-probability given the prefix before it.
    pub fn push(&mut self, tok: usize) -> f64 {
        assert!(tok <= self.model.v, "token {tok} out of range");
        let (z, route) = self.next_logits();
        let lp = z[tok] - logsumexp(&z);
        self.pending.borrow_mut().take();
        self.advance_role(tok);
        self.tokens.push(tok);
        self.history.push(Some((route, lp)));
        lp
    }

    /// Append a token without computing its probability (to build a long context cheaply).
    pub fn push_unscored(&mut self, tok: usize) {
        assert!(tok <= self.model.v, "token {tok} out of range");
        self.pending.borrow_mut().take();
        self.advance_role(tok);
        self.tokens.push(tok);
        self.history.push(None);
    }

    fn advance_role(&mut self, tok: usize) {
        if let (Some(r), Some(f)) = (&self.model.role, self.role.as_mut()) {
            r.push(f, tok);
        }
    }

    /// The next logits recomputed (bypassing the per-prefix cache), for benchmarks.
    pub fn next_logits_uncached(&self) -> Vec<f64> {
        self.pending.borrow_mut().take();
        self.next_logits().0
    }

    /// Sample the next token from the model's distribution with a uniform draw u in [0, 1).
    pub fn sample(&self, u: f64) -> usize {
        let lp = self.next_log_probs();
        let mut acc = 0.0;
        for (i, l) in lp.iter().enumerate() {
            acc += l.exp();
            if u < acc {
                return i;
            }
        }
        lp.len() - 1
    }
}
