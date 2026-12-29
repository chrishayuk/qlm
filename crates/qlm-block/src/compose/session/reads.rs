//! The session's reads: the stack's distribution at a position, the word start's read phase, and the reads a caller
//! asks for (`next_log_probs`, `base_log_probs`'s stack, `position_row`).

use super::ComposedSession;
#[cfg(feature = "test-support")]
use crate::compose::reconstruct::ReplayedReads;
use crate::compose::reconstruct::{ReadKind, Transition};
use crate::model::Model;
use crate::token_graph::BLOCK_PREFIX;
use std::ops::Deref;

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    pub(in crate::compose) fn position_limits(
        &self,
        held: u64,
        width: u64,
    ) -> Result<crate::compose::StepLimits, &'static str> {
        let tokens = self.max_tokens as u64;
        let al = self.allowance;
        let max_nodes_read = al
            .nodes_per_token
            .checked_mul(tokens)
            .and_then(|n| n.checked_add(2))
            .ok_or("node read allowance overflow")?;
        let max_held = al
            .held_per_token
            .checked_mul(tokens)
            .and_then(|n| n.checked_add(al.held_per_row_value.checked_mul(held)?))
            .and_then(|n| n.checked_add(al.held_per_width.checked_mul(width)?))
            .ok_or("held allowance overflow")?;
        Ok(crate::compose::StepLimits {
            max_nodes_read,
            max_held,
        })
    }

    pub(in crate::compose) fn record_costs(&self, costs: crate::compose::StepCosts) {
        self.step_costs.set(costs);
    }

    pub(super) fn stack_log_probs(&mut self) -> Result<Vec<f64>, String> {
        self.stack_recorded(None, &|| false)
    }
    pub(super) fn stack_recorded(
        &mut self,
        observe: Option<&crate::compose::steps::Observer<'_>>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, String> {
        // Every entry point that can populate the stack cache must see the same writes.
        let range = self.read_range();
        if !range.is_empty() && range.end <= self.below {
            self.make_reads()?;
        }
        if let Some(c) = &self.cache {
            return Ok(c.clone());
        }
        let mut lp = self.base.next_log_probs();
        let t = &self.cycle_types;
        // the steps that read the position's rows read them from the graph (none are computed when no step
        // reads them)
        let rows = match self.order.iter().any(|s| s.rows) {
            false => Vec::new(),
            true => self.position_rows(),
        };
        // physical limits: at most the document's tokens (and the position node) traversed, and
        // temporary values linear in the tokens, the rows and the distribution
        let width = lp.len() as u64;
        let held: u64 = rows.iter().map(|r| r.1.len() as u64).sum();
        let limits = self.position_limits(held, width)?;
        let mut costs = self.step_costs.get();
        // a distribution a later step reads by name is kept as it stands when it is made
        let mut kept = Vec::new();
        crate::compose::steps::keep(&self.order, &mut kept, crate::compose::steps::BASE, &lp);
        {
            let g = &mut self.doc.graph_mut();
            let below = 0..self.below;
            let account = (limits, &mut costs, cancel);
            lp = crate::compose::steps::run_recorded(
                g,
                t,
                &self.order,
                below,
                &rows,
                &mut kept,
                lp,
                account,
                None,
                observe,
            )?;
        }
        self.step_costs.set(costs);
        self.kept = kept;
        self.cache = Some(lp.clone());
        Ok(lp)
    }

    /// The distribution below the stages above the open vocabulary.
    pub(super) fn below_top(&mut self) -> Result<Vec<f64>, String> {
        self.below_top_recorded(None, &|| false)
    }

    fn below_top_recorded(
        &mut self,
        observe: Option<&crate::compose::steps::Observer<'_>>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, String> {
        if let Some(c) = &self.extended {
            return Ok(c.clone());
        }
        // inside a spelled word the base distribution is the one cached at its SPELL (the step does not read it)
        let lp = self.stack_recorded(observe, cancel)?;
        let Some(at) = self.spell_at else {
            return Ok(lp);
        };
        let width = self.spell.as_ref().map_or(lp.len(), |s| s.vocab().len()) as u64;
        let tokens = self.max_tokens as u64;
        let al = self.allowance;
        let limits = crate::compose::steps::StepLimits {
            // every Token, and the nodes of the word being spelled (fewer than the ids)
            max_nodes_read: al.nodes_per_token_in_word * tokens + 2,
            max_held: al.held_per_width * width,
        };
        let mut costs = self.step_costs.get();
        let g = &mut self.doc.graph_mut();
        let (t, account) = (&self.cycle_types, (limits, &mut costs, cancel));
        let out = crate::compose::steps::run_recorded(
            g,
            t,
            &self.order,
            at..at + 1,
            &[],
            &mut Vec::new(),
            lp,
            account,
            None,
            observe,
        )?;
        self.step_costs.set(costs);
        self.extended = Some(out.clone());
        Ok(out)
    }

    /// The steps' read phase at the current word start, outside a distribution (a push): the step chain's own
    /// [`crate::compose::steps::make_reads`] over [`Self::read_range`], the same phase [`ComposedSession::next_log_probs`] runs
    /// inside the chain. Each read is made once per word start (the policy's `begin` is not called again); a refusal
    /// writes nothing of the read (the frame's quantity mentions are document state and stay). True when it wrote.
    /// The word start's read as a push makes it when it was not asked for ([`Self::make_reads`]), committed as its own
    /// transition when it wrote ([`ReadKind::WordStart`]: the enclosing push rolls it back on failure. A refused
    /// read keeps the frame's mentions it wrote). What a replay runs for that transition.
    pub(in crate::compose) fn word_start_read(&mut self) -> Result<bool, String> {
        let start = self.transition_start();
        let made = self.make_reads();
        if self.doc.graph().len() > start.0 {
            let refused = made.is_err();
            self.commit(Transition::Read(ReadKind::WordStart { refused }), start);
        }
        made
    }

    /// What a committed read left on the graph, made again: the word start's read, and what
    /// [`crate::compose::steps::make_ready`] does. The distribution is not computed, unless a row that the graph keeps
    /// is made from one.
    pub(in crate::compose) fn repeat_read(&mut self, asked: &ReadKind) -> Result<(), String> {
        let start = self.transition_start();
        let whole = matches!(asked, ReadKind::Next);
        let from_distribution = |s: &crate::compose::steps::PlacedStep| {
            (s.op.operator().prepares_from()).is_some_and(|row| !row.starts_with(BLOCK_PREFIX))
        };
        let compute = self.order.iter().any(from_distribution);
        #[cfg(feature = "test-support")]
        let compute = match self.replayed_reads {
            ReplayedReads::Ready => compute,
            ReplayedReads::Computed => true,
            ReplayedReads::Skipped => {
                self.commit(Transition::Read(asked.clone()), start);
                return Ok(());
            }
        };
        match (compute, whole) {
            (true, true) => drop(self.read_recorded(None, &|| false)?),
            (true, false) => drop(self.stack_log_probs()?),
            (false, _) => self.ready_position(whole)?,
        }
        self.commit(Transition::Read(asked.clone()), start);
        Ok(())
    }

    /// The graph's side of a read, in the order [`Self::read_recorded`] has: the stack below the open vocabulary, and
    /// for a `whole` read the steps above it.
    fn ready_position(&mut self, whole: bool) -> Result<(), String> {
        use crate::compose::steps::{make_ready, Position};
        let reads = self.read_range();
        if !reads.is_empty() && reads.end <= self.below {
            self.make_reads()?;
        }
        let rows = match self.order.iter().any(|s| s.rows) {
            false => Vec::new(),
            true => self.position_rows(),
        };
        let (order, kept) = (self.order.clone(), self.kept.clone());
        let mut at = match &self.cache {
            // a stack that is already computed left its side when it was
            Some(stack) => Position::computed(&rows, stack.len(), &kept),
            None => {
                let mut at = Position::new(&order, &rows, self.base.model().v1());
                make_ready(&mut self.doc.graph_mut(), &order, 0..self.below, &mut at)?;
                at
            }
        };
        if !whole {
            return Ok(());
        }
        if let Some(spell) = self.spell_at {
            make_ready(&mut self.doc.graph_mut(), &order, spell..spell + 1, &mut at)?;
        }
        if !reads.is_empty() && reads.end > self.below {
            self.make_reads()?;
            make_ready(&mut self.doc.graph_mut(), &order, reads, &mut at)?;
        }
        if !self.spelling() {
            make_ready(
                &mut self.doc.graph_mut(),
                &order,
                self.complete..order.len(),
                &mut at,
            )?;
        }
        Ok(())
    }

    pub(super) fn make_reads(&mut self) -> Result<bool, String> {
        let range = self.read_range();
        if range.is_empty() {
            return Ok(false);
        }
        let mut reads = crate::compose::steps::StepReads {
            policy: self.policy.as_mut().map(|p| p.as_mut() as _),
            every: self.derive_every,
            made: 0,
        };
        let wrote = crate::compose::steps::make_reads(
            &mut self.doc.graph_mut(),
            &self.order,
            range,
            &mut reads,
        );
        let made = reads.made;
        self.count_reads(made);
        wrote
    }

    /// The steps whose read phase the session makes: the run of the order whose steps declare a word-start read
    /// ([`crate::compose::steps::read_place`], found when the session is built; none: empty). The one range both the
    /// chain's run (next_log_probs, whose transform covers the same steps) and a read at push use, so the two make the
    /// same reads; [`crate::compose::steps::make_reads`] refuses a step outside it with a read phase.
    pub(super) fn read_range(&self) -> std::ops::Range<usize> {
        self.reads_at.clone()
    }

    /// Counts `made` reads, and logs the read they kept.
    pub(super) fn count_reads(&mut self, made: usize) {
        self.reads += made;
        if made > 0 {
            self.log_read();
        }
    }

    /// The next id's log-probabilities over the session's vocabulary.
    pub fn next_log_probs(&mut self) -> Result<Vec<f64>, String> {
        self.next_observed(None, &|| false)
    }

    pub(super) fn next_observed(
        &mut self,
        observer: Option<&crate::compose::steps::Observer<'_>>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, String> {
        self.usable()?;
        (self.base.token_graph().validate_sequence())
            .map_err(|e| format!("document sequence: {e:?}"))?;
        let start = self.transition_start();
        let out = self.transition(|s| s.read_recorded(observer, cancel))?;
        self.commit(Transition::Read(ReadKind::Next), start);
        Ok(out)
    }

    /// Observe the actual input of the terminal occurrence read. Acquisition
    /// may vary its policy, but cannot reconstruct or substitute upstream scores.
    pub(crate) fn occurrence_input(&mut self) -> Result<Vec<f64>, String> {
        use crate::compose::steps::{PlacedStep, StepOperator};
        let row = std::cell::RefCell::new(None);
        let observe = |_: &crate::state::Graph,
                       _,
                       _,
                       step: &PlacedStep,
                       input: &[f64],
                       _: &[f64],
                       _: &crate::cycle::Traversal<'_>| {
            if matches!(step.op, StepOperator::Occurrences(_))
                && row.replace(Some(input.to_vec())).is_some()
            {
                return Err("duplicate occurrence read".into());
            }
            Ok(())
        };
        self.usable()?;
        self.transition(|s| {
            s.next_observed(Some(&observe), &|| false)?;
            row.take().ok_or_else(|| "no fresh occurrence input".into())
        })
    }

    /// Observe one ordinary exact-only transition. The same graph lookup
    /// and reduction must reproduce the actual output at every position.
    pub(crate) fn exact_inputs(&mut self) -> Result<(Vec<f64>, Vec<f64>), String> {
        use crate::compose::steps::{PlacedStep, StepOperator};
        let row = std::cell::RefCell::new(None);
        let observe = |g: &crate::state::Graph,
                       at,
                       _,
                       step: &PlacedStep,
                       input: &[f64],
                       output: &[f64],
                       _: &crate::cycle::Traversal<'_>| {
            let StepOperator::ExactMix(x) = &step.op else {
                return Err("expected the exact step".into());
            };
            if row.borrow().is_some() {
                return Err("multiple exact steps".into());
            }
            let read = x.read(g, at)?;
            if x.mix(input, &read)? != output {
                return Err("exact evidence differs from execution".into());
            }
            row.replace(Some((input.to_vec(), read.memory)));
            Ok(())
        };
        self.usable()?;
        self.transition(|s| {
            s.next_observed(Some(&observe), &|| false)?;
            row.take().ok_or_else(|| "no fresh exact evidence".into())
        })
    }

    pub(super) fn read_recorded(
        &mut self,
        observe: Option<&crate::compose::steps::Observer<'_>>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, String> {
        if let Some(step) = &self.numeric {
            step.read_target(&self.doc.graph())?;
        }
        let range = self.read_range();
        if !range.is_empty() && range.end <= self.below {
            let lp = self.below_top_recorded(observe, cancel)?;
            return self.at_end(lp, observe, cancel);
        }
        let lp = self.below_top_recorded(observe, cancel)?;
        if range.is_empty() {
            return self.at_end(lp, observe, cancel);
        }
        let (tokens, width) = (self.max_tokens as u64, lp.len() as u64);
        let al = self.allowance;
        let limits = crate::compose::steps::StepLimits {
            max_nodes_read: al.nodes_per_token_in_word * tokens + 2,
            max_held: al.held_per_width * width,
        };
        let mut costs = self.step_costs.get();
        let mut made = 0;
        let out = {
            let g = &mut self.doc.graph_mut();
            let (t, account) = (&self.cycle_types, (limits, &mut costs, cancel));
            // the read phase (address, select, write) and the transform, in one run of the step chain
            let mut reads = Some(crate::compose::steps::StepReads {
                policy: self.policy.as_mut().map(|p| p.as_mut() as _),
                every: self.derive_every,
                made: 0,
            });
            let out = crate::compose::steps::run_recorded(
                g,
                t,
                &self.order,
                range,
                &[],
                &mut Vec::new(),
                lp,
                account,
                reads.as_mut(),
                observe,
            );
            if let Some(r) = reads {
                made += r.made;
            }
            out
        };
        // a read written before the chain refused is counted (F1, #190 review): the count is the graph's reads
        self.count_reads(made);
        let out = out?;
        self.step_costs.set(costs);
        self.at_end(out, observe, cancel)
    }

    /// The steps at the end of the order, on the complete distribution `lp`: at a word start only (inside a
    /// spelled-out word they are silent).
    fn at_end(
        &mut self,
        lp: Vec<f64>,
        observe: Option<&crate::compose::steps::Observer<'_>>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, String> {
        let t = &self.cycle_types;
        if self.spelling() || self.complete == self.order.len() {
            return Ok(lp);
        }
        let rows = self.position_rows();
        let mut kept = self.kept.clone();
        let held: u64 = rows
            .iter()
            .map(|r| r.1.len() as u64)
            .chain(kept.iter().map(|r| r.1.len() as u64))
            .sum();
        let limits = self.position_limits(held, lp.len() as u64)?;
        let mut costs = self.step_costs.get();
        let g = &mut self.doc.graph_mut();
        let end = self.complete..self.order.len();
        let account = (limits, &mut costs, cancel);
        let out = crate::compose::steps::run_recorded(
            g,
            t,
            &self.order,
            end,
            &rows,
            &mut kept,
            lp,
            account,
            None,
            observe,
        );
        self.step_costs.set(costs);
        out
    }

    /// Row `name` of the pending position, as the distribution steps read it: one of the block's rows
    /// (`block.x`, `block.base`, `block.read.<source>`) or a distribution a step reads by name
    /// ([`PlacedStep::reads`]). Returns `None` when the position has no such row.
    /// Computing the stack can write selection edges just as [`ComposedSession::next_log_probs`]
    /// does. A successful call records a row read without consuming the next token.
    pub fn position_row(&mut self, name: &str) -> Result<Option<Vec<f64>>, String> {
        self.usable()?;
        (self.base.token_graph().validate_sequence())
            .map_err(|e| format!("document sequence: {e:?}"))?;
        let start = self.transition_start();
        self.transition(|s| s.stack_log_probs())?;
        self.commit(Transition::Read(ReadKind::Row(name.to_string())), start);
        Ok((self.pending_rows().into_iter())
            .find(|r| r.0 == name)
            .map(|r| r.1))
    }

    /// The pending position's rows for a step placed at the end or settling a word: the block's rows and the
    /// kept distributions.
    pub(super) fn pending_rows(&self) -> Vec<(String, Vec<f64>)> {
        let mut rows = self.position_rows();
        rows.extend(
            self.kept
                .iter()
                .map(|(name, row)| (name.clone(), row.to_vec())),
        );
        rows
    }
}
