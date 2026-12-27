//! The session's pushes: an id checked, then taken by the computation reads, the open vocabulary and the steps, and
//! committed as one transition.

use super::ComposedSession;
use crate::compose::reconstruct::Transition;
use crate::compose::steps::PlacedStep;
use crate::model::Model;
use qlm_wgraph::Mode;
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

    /// Whether `tok` may be pushed now (in range, valid in the open vocabulary's mode, and, when
    /// it reaches the base story session, accepted there: within its limit and with room in its
    /// token graph, so an open region or a spent shared budget refuses it before anything
    /// changes).
    pub(super) fn admissible(&self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        self.usable()?;
        crate::readout::rows::token_origin(origin)?;
        crate::compose::steps::accepts(&self.order, origin)?;
        if origin.is_none() && self.base.needs_origin() {
            return Err("an id without its origin under an admission policy".into());
        }
        if self.pushed >= self.max_tokens {
            return Err(format!("the session is limited to {} ids", self.max_tokens));
        }
        if tok as usize >= self.n_vocab() {
            return Err(format!(
                "token {tok} outside the vocabulary 0..{}",
                self.n_vocab()
            ));
        }
        let base_tok = match &self.spell {
            None => Some(tok),
            Some(s) => {
                let g = self.doc.graph();
                if self.spelling.is_none() && tok == s.vocab().spell_id() && g.open_regions() > 0 {
                    return Err("SPELL while a region is open: a spelled word has its own".into());
                }
                let base = s.accept_id(&g, self.spelling.as_ref(), tok)?;
                if self.spelling.is_some() && base.is_some() {
                    // The base was checked at SPELL, before opening its region.
                    drop(g);
                    return self.check_graph_settlement();
                }
                base
            }
        };
        match base_tok {
            Some(b) => {
                self.base
                    .check_push(b as usize)
                    .map_err(|e| e.to_string())?;
                self.check_graph_settlement()
            }
            None => Ok(()),
        }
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
    /// limit, not valid in the current mode, or refused by the base story session: its limit, an
    /// open region on the document graph, a spent budget) changes nothing. A failure after those
    /// checks ends the session ([`ComposedSession::broken`]).
    ///
    /// **Spelled words and regions.** A word being spelled is state on the document's working graph, in a
    /// region of its own from SPELL to its end. So every id of a spelled word (SPELL, a character, the end of
    /// the word) is refused while the caller holds a region open on that graph: the cause named is the open
    /// region. SPELL is also refused, by name, when the checkpoint's declared budget of spelled words is spent
    /// ([`crate::compose::SpellStep::room`]).
    pub fn push_unscored(&mut self, tok: u32) -> Result<(), String> {
        self.append(tok, None)
    }

    /// [`ComposedSession::push_unscored`] of an id `origin` produced. A spelled word is one base
    /// token: its origin is the last of its ids' that was not observed, and observed only if
    /// all were.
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
        let advanced = self.advance_steps(tok, origin)?;
        self.forget_extended();
        let base_tok = match self.spell.is_some() {
            false => Some(tok),
            true => self.push_spell(tok, origin, cancel)?,
        };
        // the steps' rows for the spelled word: written on its Goal (in the word's region), through the one routine
        let word_rows: Vec<(String, Vec<f64>)> = (advanced.iter())
            .flat_map(|a| a.word_rows.iter().cloned())
            .collect();
        if !word_rows.is_empty() {
            let goal = (self.spelling.as_ref())
                .map(|open| open.goal)
                .ok_or("a step wrote rows for a spelled word where none is being spelled")?;
            let rows: Vec<crate::cycle::GraphWrite> = (word_rows.into_iter())
                .map(|(name, values)| crate::cycle::GraphWrite::Row {
                    at: crate::cycle::Place::Node(goal),
                    name,
                    values,
                })
                .collect();
            let applied = crate::cycle::apply_writes(&mut self.doc.graph_mut(), None, &rows)
                .map_err(|e| e.to_string())?;
            self.written.extend(applied);
        }
        self.incomplete = true;
        self.pushed += 1;
        self.word_stated |= !origin.is_some_and(crate::compose::numeric_step::author::produced);
        self.word_any_origin |= origin.is_some();
        self.word_origin = match (self.word_origin, origin) {
            (Some(w), None | Some(Mode::Observed)) => Some(w),
            (_, o) => o,
        };
        if let Some(b) = base_tok {
            // the word ends: its author was given to the steps' transitions ([`Self::word_author_with`])
            let origin = self.word_origin.take();
            self.word_stated = false;
            self.word_any_origin = false;
            // A spelled word ends: its rows for its Token are taken and its region goes, before any other step
            // settles. The other steps write rows on the newest Token as they settle, and nothing outside a
            // region can be written while it is open.
            let mut spelled = Vec::new();
            let mut surface = None;
            if let (Some(s), Some(open)) = (&self.spell, self.spelling.take()) {
                let mut g = self.doc.graph_mut();
                surface = Some(s.text(&g, open.goal)?);
                spelled.push(open.finish(s, &mut g)?);
            }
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
            let (runs, mut prepared) =
                (self.runs_key(), crate::compose::steps::Prepared::default());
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
                    b,
                    (origin, width as usize),
                    crate::compose::steps::Account {
                        limits,
                        costs: &mut costs,
                        cancel,
                        prepared: &mut prepared,
                    },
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
                        b,
                        (origin, width as usize),
                        crate::compose::steps::Account {
                            limits,
                            costs: &mut costs,
                            cancel,
                            prepared: &mut prepared,
                        },
                    )?);
                }
            }
            settled.extend(spelled);
            // what the steps' transitions by this id leave on the word's Token
            settled.extend(advanced.into_iter().filter_map(|a| a.settlement));
            self.write_token(b, origin, surface.as_deref())?;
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
            self.derived.prepared(runs, prepared);
            self.forget_position();
        }
        self.incomplete = false;
        // the Token this id made from a word (not a spelled word's): reconstruction pushes that Token's current word
        let token = (base_tok == Some(tok)).then(|| self.doc.graph().token_nodes().len() - 1);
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

    /// Every step's transition by `tok` ([`crate::cycle::Operator::advance`]), before anything of it is on the graph:
    /// each step's room is checked first; the read of this word start is made if it was not (so a document pushed
    /// without reading holds the same reads as one that was read); then each step advances, given the distribution
    /// below it where it reads it.
    pub(super) fn advance_steps(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
    ) -> Result<Vec<crate::cycle::Advance>, String> {
        // refused before anything changes: what a step may write must fit, whatever the id turns out to end
        for s in &self.order {
            s.op.operator().room(&self.doc.graph())?;
        }
        if self.word_start_read()? {
            // Recheck after the read consumed graph capacity. A failed push
            // rolls back its internal read with the rest of the request.
            self.admissible(tok, origin)?;
        }
        let author = self.word_author_with(origin);
        // from here a failure ends the transition part-way: the session's rollback replays it
        self.incomplete = true;
        let mut out = Vec::with_capacity(self.order.len());
        for i in 0..self.order.len() {
            let op = self.order[i].op.clone();
            let reads_below = op.operator().reads_below(&self.doc.graph(), tok)?;
            let below = match reads_below {
                // the distribution below the steps above the open vocabulary: what a step placed there reads
                true if (self.below..self.complete).contains(&i) && Some(i) != self.spell_at => {
                    self.below_top()?
                }
                true => {
                    return Err(format!(
                        "step '{}' reads the distribution below it at a push: only a step above the open \
                         vocabulary can",
                        self.order[i].name
                    ))
                }
                // not read for this id: any row of the right width
                false => vec![0.0; self.n_vocab()],
            };
            let mut at = crate::cycle::AdvanceAt {
                author,
                said: &mut self.traces,
            };
            out.push(
                op.operator()
                    .advance(&self.doc.graph(), tok, &below, &mut at)?,
            );
        }
        Ok(out)
    }

    /// The author the word in progress has with an id of origin `origin` added: from its ids' origins so far and
    /// this one's ([`crate::compose::author::word`]). Given to every step's transition; a step writes it only where
    /// the id ends the word.
    fn word_author_with(&self, origin: Option<Mode>) -> Option<Mode> {
        use crate::compose::numeric_step::author;
        let stated = self.word_stated | !origin.is_some_and(author::produced);
        let any_origin = self.word_any_origin | origin.is_some();
        let last = match (self.word_origin, origin) {
            (Some(w), None | Some(Mode::Observed)) => Some(w),
            (_, o) => o,
        };
        author::word(stated, any_origin, last.filter(|&m| author::produced(m)))
    }

    /// The open vocabulary's push: the base token to push next, if any. SPELL opens the word's region on the
    /// document graph; a character adds its node there.
    pub(super) fn push_spell(
        &mut self,
        tok: u32,
        origin: Option<Mode>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<u32>, String> {
        let s = self.spell.clone().expect("spell");
        let start = if self.spelling.is_none() && tok == s.vocab().spell_id() {
            let lp = self.stack_recorded(None, cancel)?;
            let room = self
                .base
                .check_push(s.vocab().unk as usize)
                .map_err(|e| e.to_string());
            Some((s.key(&lp)?, room))
        } else {
            None
        };
        if start.is_some() || self.spelling.is_some() {
            self.incomplete = true;
        }
        let (base, applied) = s.take_id(
            &mut self.doc.graph_mut(),
            &mut self.spelling,
            tok,
            origin,
            self.max_tokens - self.pushed,
            start,
        )?;
        if let Some(writes) = applied {
            self.written.extend(writes);
        }
        Ok(base)
    }
}
