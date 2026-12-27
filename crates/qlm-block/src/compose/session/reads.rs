//! The session's reads: the stack's distribution at a position, the word start's read phase, and the reads a caller
//! asks for (`next_log_probs`, `base_log_probs`'s stack, `position_row`).

use super::{ComposedSession, Derived};
use crate::compose::reconstruct::{ReadKind, Transition};
use crate::model::Model;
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
            self.derived.reused(Derived::Stack);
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
        let (runs, mut prepared) = (self.runs_key(), crate::compose::steps::Prepared::default());
        let mut costs = self.step_costs.get();
        // a distribution a later step reads by name is kept as it stands when it is made
        let mut kept = Vec::new();
        crate::compose::steps::keep(&self.order, &mut kept, crate::compose::steps::BASE, &lp);
        {
            let g = &mut self.doc.graph_mut();
            let below = 0..self.below;
            let account = crate::compose::steps::Account {
                limits,
                costs: &mut costs,
                cancel,
                prepared: &mut prepared,
            };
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
        self.derived.prepared(runs, prepared);
        self.kept = kept;
        self.cache = Some(lp.clone());
        let key = self.derived_key(0..self.below);
        self.derived.built(Derived::Stack, key);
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
            self.derived.reused(Derived::Extended);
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
        let (runs, mut prepared) = (self.runs_key(), crate::compose::steps::Prepared::default());
        let mut costs = self.step_costs.get();
        let g = &mut self.doc.graph_mut();
        let (t, account) = (
            &self.cycle_types,
            crate::compose::steps::Account {
                limits,
                costs: &mut costs,
                cancel,
                prepared: &mut prepared,
            },
        );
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
        self.derived.prepared(runs, prepared);
        self.extended = Some(out.clone());
        let key = self.derived_key(at..at + 1);
        self.derived.built(Derived::Extended, key);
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

    pub(super) fn make_reads(&mut self) -> Result<bool, String> {
        let range = self.read_range();
        if range.is_empty() {
            return Ok(false);
        }
        let mut reads = crate::compose::steps::StepReads {
            policy: self.policy.as_mut().map(|p| p.as_mut() as _),
            every: self.derive_every,
            made: 0,
            written: Default::default(),
        };
        let wrote = crate::compose::steps::make_reads(
            &mut self.doc.graph_mut(),
            &self.order,
            range,
            &mut reads,
        );
        let (made, written) = (reads.made, reads.written);
        self.count_reads(made, written);
        wrote
    }

    /// The steps whose read phase the session makes: the run of the order whose steps declare a word-start read
    /// ([`crate::compose::steps::read_place`], found when the session is built; none: empty). The one range both the
    /// chain's run (next_log_probs, whose transform covers the same steps) and a read at push use, so the two make the
    /// same reads; [`crate::compose::steps::make_reads`] refuses a step outside it with a read phase.
    pub(super) fn read_range(&self) -> std::ops::Range<usize> {
        self.reads_at.clone()
    }

    /// Counts `made` reads, keeps what they wrote ([`Self::last_read_writes`]) and logs the read they kept.
    pub(super) fn count_reads(&mut self, made: usize, written: crate::cycle::AppliedWrites) {
        self.reads += made;
        if made > 0 {
            self.read_written = written;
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
        if let Some(tg) = self.base.token_graph_ref() {
            tg.validate_sequence()
                .map_err(|e| format!("document sequence: {e:?}"))?;
        }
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
        let observe = |_: &qlm_wgraph::Graph,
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
        let observe = |g: &qlm_wgraph::Graph,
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
        let (runs, mut prepared) = (self.runs_key(), crate::compose::steps::Prepared::default());
        let mut costs = self.step_costs.get();
        let (mut made, mut written) = (0, crate::cycle::AppliedWrites::default());
        let out = {
            let g = &mut self.doc.graph_mut();
            let (t, account) = (
                &self.cycle_types,
                crate::compose::steps::Account {
                    limits,
                    costs: &mut costs,
                    cancel,
                    prepared: &mut prepared,
                },
            );
            // the read phase (address, select, write) and the transform, in one run of the step chain
            let mut reads = Some(crate::compose::steps::StepReads {
                policy: self.policy.as_mut().map(|p| p.as_mut() as _),
                every: self.derive_every,
                made: 0,
                written: Default::default(),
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
                written = r.written;
            }
            out
        };
        // a read written before the chain refused is counted (F1, #190 review): the count is the graph's reads
        self.count_reads(made, written);
        self.derived.prepared(runs, prepared);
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
        let (runs, mut prepared) = (self.runs_key(), crate::compose::steps::Prepared::default());
        let mut costs = self.step_costs.get();
        let g = &mut self.doc.graph_mut();
        let end = self.complete..self.order.len();
        let account = crate::compose::steps::Account {
            limits,
            costs: &mut costs,
            cancel,
            prepared: &mut prepared,
        };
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
        self.derived.prepared(runs, prepared);
        out
    }

    /// Row `name` of the pending position, as the distribution steps read it: one of the block's rows
    /// (`block.x`, `block.base`, `block.read.<source>`) or a distribution a step reads by name
    /// ([`PlacedStep::reads`]). Returns `None` when the position has no such row.
    /// Computing the stack can write selection edges just as [`ComposedSession::next_log_probs`]
    /// does. A successful call records a row read without consuming the next token.
    pub fn position_row(&mut self, name: &str) -> Result<Option<Vec<f64>>, String> {
        self.usable()?;
        if let Some(tg) = self.base.token_graph_ref() {
            tg.validate_sequence()
                .map_err(|e| format!("document sequence: {e:?}"))?;
        }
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
