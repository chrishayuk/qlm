//! The session's pushes: an id checked, then taken by the steps, and committed as one transition.

use super::ComposedSession;
use crate::compose::reconstruct::Transition;
use crate::compose::steps::PlacedStep;
use crate::model::Model;
use crate::state::Mode;
use std::ops::Deref;

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// Push an id and return its log-probability (nats).
    /// A refused id changes nothing (as [`ComposedSession::push_unscored`]): it is checked before
    /// the distribution is computed.
    pub fn push(&mut self, tok: u32) -> Result<f64, String> {
        self.scored(tok, None)
    }

    /// [`ComposedSession::push`] of an id `origin` produced.
    pub fn push_from(&mut self, tok: u32, origin: Mode) -> Result<f64, String> {
        self.scored(tok, Some(origin))
    }

    /// A scored push: the read of the distribution and the push, one request (a failure of the push takes the read
    /// with it).
    pub(super) fn scored(&mut self, tok: u32, origin: Option<Mode>) -> Result<f64, String> {
        self.push_cancellable(tok, origin, &|| false)
    }

    /// A scored push with cancellation at entry and during dependency walks.
    /// Interrupted reads and settlements roll back together.
    pub fn push_cancellable(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<f64, String> {
        if cancel() {
            return Err("push cancelled".into());
        }
        self.admissible(tok, origin)?;
        self.transition(|s| {
            let lp = s.next_observed(None, cancel)?;
            let x = *lp
                .get(tok as usize)
                .ok_or_else(|| format!("token {tok} outside the vocabulary 0..{}", lp.len()))?;
            s.append_checked(tok, origin, cancel)?;
            Ok(x)
        })
    }

    /// Whether `tok` may be pushed now (in range, and accepted by the base story session: within its limit and with room in its
    /// token graph, so an open region or a spent shared budget refuses it before anything
    /// changes).
    pub(super) fn admissible(&self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        self.usable()?;
        crate::token_graph::token_origin(origin)?;
        crate::compose::steps::accepts(&self.order, origin)?;
        if self.pushed >= self.max_tokens {
            return Err(format!("the session is limited to {} ids", self.max_tokens));
        }
        if tok as usize >= self.n_vocab() {
            return Err(format!(
                "token {tok} outside the vocabulary 0..{}",
                self.n_vocab()
            ));
        }
        self.base
            .check_push(tok as usize)
            .map_err(|e| e.to_string())?;
        self.check_graph_settlement()
    }

    /// Refuse a graph-only settlement whose declared cost exceeds
    /// the current allowance before a push would require rollback.
    /// Replay uses each committed transition’s recorded allowance.
    /// This probe charges nothing. Settlement admits the live graph.
    fn check_graph_settlement(&self) -> Result<(), String> {
        let g = self.doc.graph();
        let limits = self.position_limits(0, self.base.model().v1() as u64)?;
        let mut probe = self.step_costs();
        for step in &self.order[..self.below] {
            if !step.rows && crate::compose::steps::settles(step) {
                probe.admit(&g, &step.name, step.op.operator(), limits)?;
            }
        }
        Ok(())
    }

    /// Push an id without scoring it (a prompt). A refused id (outside the vocabulary, past the
    /// limit, or refused by the base story session: its limit, an
    /// open region on the document graph, a spent budget) changes nothing. A failure after those
    /// checks ends the session ([`ComposedSession::broken`]).
    pub fn push_unscored(&mut self, tok: u32) -> Result<(), String> {
        self.append(tok, None)
    }

    /// [`ComposedSession::push_unscored`] of an id `origin` produced.
    pub fn push_unscored_from(&mut self, tok: u32, origin: Mode) -> Result<(), String> {
        self.append(tok, Some(origin))
    }

    pub(super) fn append(&mut self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        self.push_unscored_cancellable(tok, origin, &|| false)
    }

    /// Direct settlement with the same cancellation and rollback contract.
    pub fn push_unscored_cancellable(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        if cancel() {
            return Err("push cancelled".into());
        }
        self.append_checked(tok, origin, cancel)
    }

    fn append_checked(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        self.admissible(tok, origin)?;
        // A projected load and its caller can both poll while unwinding.
        // Once a push observes cancellation, never re-enter its caller.
        let stopped = std::cell::Cell::new(false);
        self.transition(|s| {
            s.append_admitted(tok, origin, &|| {
                if !stopped.get() {
                    stopped.set(cancel());
                }
                stopped.get()
            })
        })
    }

    /// [`Self::append`] once its checks passed.
    pub(super) fn append_admitted(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        let start = self.transition_start();
        // the read of this word start is made if it was not, so a document pushed without reading holds the same reads as
        // one that was read
        if self.word_start_read()? {
            // Recheck after the read consumed graph capacity. A failed push
            // rolls back its internal read with the rest of the request.
            self.admissible(tok, origin)?;
        }
        // from here a failure ends the transition part-way: the session's rollback replays it
        self.incomplete = true;
        self.pushed += 1;
        {
            // what the steps write on this word's Token, from the graph before the word is on it
            self.written = Default::default();
            // (the steps that read the position's rows first, in order; then those that read the graph alone)
            let with_rows = |s: &&PlacedStep| s.rows;
            let needs_rows = self
                .order
                .iter()
                .filter(with_rows)
                .any(crate::compose::steps::settles);
            if needs_rows {
                self.stack_recorded(None, cancel)?;
            }
            let mut costs = self.step_costs();
            let width = self.base.model().v1() as u64;
            let mut settled = Vec::new();
            if needs_rows {
                let rows = self.pending_rows();
                let limits =
                    self.position_limits(rows.iter().map(|r| r.1.len() as u64).sum(), width)?;
                let steps: Vec<&PlacedStep> = self.order.iter().filter(with_rows).collect();
                settled = crate::compose::steps::settle(
                    &mut self.doc.graph_mut(),
                    &self.order,
                    &steps,
                    &rows,
                    tok,
                    (origin, width as usize),
                    (limits, &mut costs, cancel),
                )?;
            }
            let limits = self.position_limits(0, width)?;
            for step in self.order[..self.below].iter().filter(|s| !s.rows) {
                if crate::compose::steps::settles(step) {
                    settled.extend(crate::compose::steps::settle(
                        &mut self.doc.graph_mut(),
                        &self.order,
                        &[step],
                        &[],
                        tok,
                        (origin, width as usize),
                        (limits, &mut costs, cancel),
                    )?);
                }
            }
            self.write_token(tok, origin)?;
            if !settled.is_empty() {
                let mut g = self.doc.graph_mut();
                let token = *g
                    .token_nodes()
                    .last()
                    .ok_or("a pushed word has no Token node")?;
                let meter = crate::cycle::Traversal::new(limits, costs, cancel);
                self.written = crate::compose::steps::write(
                    &mut g,
                    token,
                    &settled,
                    &mut meter.visitor(crate::cycle::Physical {
                        nodes_read: 0,
                        held: 0,
                    }),
                )?;
                if !self.written.is_empty()
                    && self
                        .order
                        .iter()
                        .any(|p| p.op.operator().needs_declaration())
                {
                    // Every downstream use sees the observation's revisions
                    // and earlier results in this topological pass. A use
                    // cannot consume a shared wake-up on a sibling's behalf.
                    let zero = crate::cycle::Physical::default();
                    let mut executed = 0_u64;
                    let mut work = 0_u64;
                    for step in &self.order {
                        let op = step.op.operator();
                        let mut visit = meter.visitor(zero);
                        if let Some((writes, used)) =
                            op.react(&g, token, &self.written, &mut visit, cancel)?
                        {
                            if used > op.work() {
                                return Err("reaction exceeds declared work".into());
                            }
                            work = work.checked_add(used).ok_or("reaction work overflow")?;
                            executed += 1;
                            let delta =
                                crate::compose::steps::write(&mut g, token, &[writes], &mut visit)?;
                            self.written.extend(delta);
                        }
                    }
                    costs = meter.costs();
                    costs.work = costs
                        .work
                        .checked_add(work)
                        .ok_or("reaction work overflow")?;
                    costs.applications = costs
                        .applications
                        .checked_add(executed)
                        .ok_or("reaction count overflow")?;
                } else {
                    costs = meter.costs();
                }
            }
            self.record_costs(costs);
            self.forget_position();
        }
        self.incomplete = false;
        // the Token this id made: reconstruction pushes that Token's current word
        let token = Some(self.doc.graph().token_nodes().len() - 1);
        self.commit(
            Transition::Push {
                id: tok,
                origin,
                token,
            },
            start,
        );
        Ok(())
    }
}
