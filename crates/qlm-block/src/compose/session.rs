//! The composed session: the model's story session, the stages in order, the open vocabulary,
//! and the stages above it, behind one `next_log_probs` / `push` interface.

use super::document::Document;
use super::numeric::ReadPolicy;
use super::numeric_step::{NumericStep, Pending};
use super::reconstruct::{ReadKind, Transition};
use super::steps::PlacedStep;
use super::SpellStep;
use crate::model::Model;
use crate::story::{StoryAdmission, StorySession, UNTRACKED};
use crate::token_graph::BLOCK_PREFIX;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Mode, StateBudgets};
use std::ops::Deref;

mod invoke_rows;
pub use invoke_rows::{InvokeRowsConfig, RowPositions};
use std::sync::Arc;

/// One document run through a composition (see the module docs of [`super`]).
pub struct ComposedSession<M: Deref<Target = Model> + Clone> {
    base: StorySession<M>,
    /// The order: every step of the session, as it is applied. `order[..below]` stand below the open
    /// vocabulary (their result is one distribution per position, cached); then the open vocabulary's step
    /// (`spell_at`) and the computation reads' (`numeric_at`); `order[complete..]` apply to the complete
    /// distribution, at a word start only.
    order: Vec<PlacedStep>,
    below: usize,
    spell_at: Option<usize>,
    numeric_at: Option<usize>,
    complete: usize,
    /// The open vocabulary's operator.
    spell: Option<Arc<SpellStep>>,
    /// The word being spelled: a handle on its region of the document graph.
    spelling: Option<Spelling>,
    /// The distribution over the extended vocabulary at this position and prefix (until the next id).
    extended: Option<Vec<f64>>,
    /// The computation reads above the open vocabulary. The session holds the read's policy (the selector),
    /// and the accounts of the values said (a report).
    numeric: Option<Arc<NumericStep>>,
    policy: Option<Box<dyn ReadPolicy>>,
    traces: Vec<super::ValueTrace>,
    reads: usize,
    max_tokens: usize,
    /// The coefficients of each application's physical limits (the caller's; see [`StepAllowance`]).
    allowance: super::steps::StepAllowance,
    pushed: usize,
    /// The stack's distribution over the base vocabulary at the current position, once computed.
    cache: Option<Vec<f64>>,
    /// The earlier distributions of the pending position that steps read by name ([`PlacedStep::reads`]);
    /// they belong to `cache` and are dropped with it.
    kept: Vec<(String, Vec<f64>)>,
    /// The graph writes applied when the last word was accepted (for traces and replay).
    written: crate::cycle::AppliedWrites,
    /// What produced that word so far: the last of its ids' origins that was not observed.
    word_origin: Option<Mode>,
    /// Whether an id of the word so far was stated, or pushed without an origin; and whether any had an origin.
    word_stated: bool,
    word_any_origin: bool,
    /// The document's shared state: tokens and working graph.
    doc: Document,
    /// Set from a push's first change until it completes, and by any read or push that fails after its checks
    /// ([`Self::transition`]): the session then refuses every later read, push and edit (a terminal state, not
    /// semantic state: no reconstruction runs on such a session).
    pub(super) incomplete: bool,
    /// The computation reads run their derivations at every word start, whatever the gate (rows only:
    /// [`ComposedSession::invoke_rows`]); false otherwise.
    derive_every: bool,
    /// The cycle's types on the document's graph.
    cycle_types: crate::cycle::CycleTypes,
    step_costs: std::cell::Cell<super::steps::StepCosts>,
    /// For the record: where the composition and the numeric read's policy come from.
    sources: Sources,
    /// The caller's edits of the working graph, in order ([`super::graph_edit`]).
    pub(super) graph_edits: Vec<super::graph_edit::GraphEdit>,
    /// The numeric reads made, for their accounts ([`super::read_log`]).
    pub(super) read_log: Vec<super::read_log::ReadEntry>,
    /// The committed transitions, in order, with what each created ([`super::reconstruct`]).
    pub(super) log: Vec<super::reconstruct::Committed>,
    /// How node ids carry across the reconstructions this session adopted ([`super::reconstruct::Epochs`]).
    pub(super) epochs: super::reconstruct::Epochs,
    /// How the session was made: what every reconstruction of it builds from (the one construction path).
    pub(super) recipe: std::rc::Rc<super::reconstruct::Recipe<M>>,
    /// A reconstruction fault to inject at a transition (tests, feature `reconstruct-fault`).
    #[cfg(feature = "reconstruct-fault")]
    pub(super) fault: Option<usize>,
}

/// What a composed session's record says of the parts the model's id does not cover.
#[derive(Clone, Default)]
pub(crate) struct Sources {
    /// The checkpoint whose composition it is.
    pub composition: Option<String>,
    /// The numeric read's derivation policy: the composition's own (`true`), or the caller's;
    /// `None`: no numeric read.
    pub own_policy: Option<bool>,
    /// How offered capabilities are executed: `"none"`, `"checked"` or `"unchecked"`.
    pub acquired_execution: &'static str,
    /// The execution contracts in force for the offered capabilities, in the order they are offered.
    pub contracts: Vec<String>,
}

/// Graph nodes a pushed token may bring with it (its Token, and the reads and Results it can start; the numeric read adds its own, mentions included).
pub const NODES_PER_TOKEN: usize = 4;

/// The refusal of every read, push and edit after a transition failed part way.
pub const BROKEN: &str = "an earlier read or push failed part way: start a new session";

/// The record's key for the reconstruction epoch (present once a reconstruction was adopted).
pub const RECORD_EPOCH: &str = "epoch";
/// Nodes and edges beyond those of the pushed tokens (a document's own fixed nodes).
pub const DOCUMENT_SPARE: usize = 16;

/// The budgets of a composed session's document graph: typed nodes at most a few per pushed id,
/// edges per node bounded likewise.
pub fn document_budgets(max_tokens: usize) -> StateBudgets {
    StateBudgets {
        max_nodes: (max_tokens.saturating_mul(NODES_PER_TOKEN)).saturating_add(DOCUMENT_SPARE),
        max_edges: max_tokens.saturating_add(DOCUMENT_SPARE),
        max_dense_values: 0,
    }
}

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// A session over `base` with the steps `order` applied in order (each a step of the cycle) and the open
    /// vocabulary (if any) on top, over a document on the working graph the base story session writes its Token nodes
    /// into ([`Document::with_token_nodes`]); it must be empty; at most `max_tokens` ids are pushed. Crate-private:
    /// a session is made by its composition's recipe ([`super::Composition::session_with`]), the one construction
    /// path, so every session can be reconstructed.
    ///
    /// Refusals are text (`String`) until 17 Dec 2026, when the constructors return a typed error (RETIREMENT-PLAN).
    pub(crate) fn with_order(
        base: StorySession<M>,
        mut order: Vec<PlacedStep>,
        spell: Option<Arc<SpellStep>>,
        max_tokens: usize,
        doc: Document,
        recipe: std::rc::Rc<super::reconstruct::Recipe<M>>,
    ) -> Result<Self, String> {
        {
            let same = (base.token_graph_ref())
                .is_some_and(|tg| std::rc::Rc::ptr_eq(&tg.graph(), &doc.shared()));
            if !same {
                return Err(
                    "a document whose tokens are graph nodes needs the base story session on its graph"
                        .into(),
                );
            }
            if base.state().tokens() != doc.len() {
                return Err(
                    "the document and its base story session disagree on the tokens".into(),
                );
            }
        }
        if let Some(s) = &spell {
            if s.vocab().base != base.model().v1() {
                return Err(format!(
                    "the open vocabulary extends {} ids, the model has {}",
                    s.vocab().base,
                    base.model().v1()
                ));
            }
        }
        let cycle_types = crate::cycle::CycleTypes::intern(&mut doc.graph_mut(), 1);
        let below = order.len();
        super::steps::check(&order, &[below])?;
        if let Some(s) = &spell {
            order.push(PlacedStep {
                rows: false,
                reads: Vec::new(),
                name: "spell".into(),
                from: "prediction/spell/below".into(),
                to: "prediction/spell".into(),
                op: super::steps::StepOperator::Spell(s.clone()),
            });
        }
        Ok(ComposedSession {
            base,
            below,
            spell_at: spell.as_ref().map(|_| below),
            numeric_at: None,
            complete: order.len(),
            order,
            spell,
            spelling: None,
            extended: None,
            numeric: None,
            policy: None,
            traces: Vec::new(),
            reads: 0,
            max_tokens,
            allowance: super::steps::StepAllowance::STANDARD,
            pushed: 0,
            cache: None,
            kept: Vec::new(),
            written: Default::default(),
            word_origin: None,
            word_stated: false,
            word_any_origin: false,
            doc,
            incomplete: false,
            derive_every: false,
            cycle_types,
            step_costs: Default::default(),
            sources: Sources {
                composition: None,
                own_policy: None,
                acquired_execution: "none",
                contracts: Vec::new(),
            },
            graph_edits: Vec::new(),
            read_log: Vec::new(),
            log: Vec::new(),
            epochs: Default::default(),
            recipe,
            #[cfg(feature = "reconstruct-fault")]
            fault: None,
        })
    }

    /// The same (empty) session with `steps` at the end of its order: they apply to the complete distribution
    /// (above the open vocabulary and the computation reads), at a word start only.
    pub(super) fn with_complete(mut self, steps: Vec<PlacedStep>) -> Result<Self, String> {
        self.order.extend(steps);
        super::steps::check(&self.order, &[self.below, self.complete])?;
        Ok(self)
    }

    /// What the distribution steps have cost so far: logical work and physical cost, kept apart.
    pub fn step_costs(&self) -> super::steps::StepCosts {
        self.step_costs.get()
    }

    /// The position's dense rows for the steps to read: the block's readout input, its state with empty read
    /// columns, and each read's contribution, as the inspection call reports them.
    fn position_rows(&self) -> Vec<(String, Vec<f64>)> {
        let i = self.base.inspect();
        let mut rows = vec![
            (format!("{BLOCK_PREFIX}x"), i.x),
            (format!("{BLOCK_PREFIX}base"), i.reads.base),
        ];
        for p in i.reads.parts {
            rows.push((format!("{BLOCK_PREFIX}read.{}", p.source), p.contribution));
        }
        rows
    }

    /// The session with step allowance `allowance` (see [`super::StepAllowance`]): the coefficients of the physical
    /// limits every application is checked against before it writes. A larger allowance admits longer documents
    /// and changes nothing computed for a document the smaller one admits.
    pub fn with_allowance(mut self, allowance: super::StepAllowance) -> Self {
        self.allowance = allowance;
        self
    }

    /// The step allowance in force.
    pub fn allowance(&self) -> super::StepAllowance {
        self.allowance
    }

    /// The same (empty) session whose base model's story read and story memory see only the
    /// sentences `admission` admits ([`StorySession::with_admission`]). Every id must then come
    /// with its origin. The composed stages take no policy: they read the whole document.
    pub fn with_admission(mut self, admission: StoryAdmission) -> Self {
        self.base = self.base.with_admission(admission);
        self
    }

    pub(super) fn with_sources(mut self, sources: Sources) -> Self {
        self.sources = sources;
        self
    }

    /// What produced this session's results: [`StorySession::record`], and the parts a model's id
    /// does not cover: `composition`, the id of the checkpoint it was read from, and `read_policy`,
    /// what scores the numeric read's derivations (`"composition"`: its own scorer; `"none"`: there
    /// is no such read). Either is `"untracked"` if the caller gave it: the record then does not
    /// identify the run. `acquired_execution` says how the capabilities the read offers are executed (`"none"`:
    /// it offers none; `"checked"`: each under its execution contract, listed in `execution_contracts`;
    /// `"unchecked"`: on their declared domains alone). `interventions` ([`super::graph_edit::RECORD_KEY`]) lists the
    /// caller's graph edits, and is present only when there were any.
    pub fn record(&self) -> serde_json::Value {
        let mut r = self.base.record();
        let s = &self.sources;
        r["composition"] = s.composition.as_deref().unwrap_or(UNTRACKED).into();
        r["read_policy"] = match s.own_policy {
            Some(true) => "composition",
            Some(false) => UNTRACKED,
            None if self.numeric.is_none() => "none",
            None => UNTRACKED,
        }
        .into();
        r["acquired_execution"] = s.acquired_execution.into();
        r["execution_contracts"] = s.contracts.clone().into();
        if self.epoch() > super::reconstruct::Epoch::default() {
            r[RECORD_EPOCH] = self.epoch().0.into();
        }
        if !self.graph_edits.is_empty() {
            let edits = self.graph_edits.iter().map(|i| i.to_json()).collect();
            r[super::graph_edit::RECORD_KEY] = serde_json::Value::Array(edits);
        }
        r
    }

    /// The id of the supplied operation set this engine resolves supplied Results in (`SuppliedSet::id`): with the
    /// checkpoint id, it identifies what a numeric read could compute. It is fixed by the engine revision, so it is
    /// not part of [`Self::record`] (whose fields a zero-difference gate compares).
    pub fn supplied_set(&self) -> Result<&'static str, String> {
        crate::quantity::supplied::set().map(|s| s.id())
    }

    /// With the computation reads above the open vocabulary, their derivations scored by `policy`. The word stream
    /// they read is the step's, from the Token nodes ([`NumericStep::words`]).
    pub fn with_numeric(
        mut self,
        step: Arc<NumericStep>,
        policy: Box<dyn ReadPolicy>,
    ) -> Result<Self, String> {
        if self.spell.is_none() {
            return Err("the computation reads need the open vocabulary below them".into());
        }
        if step.base_words() != self.base.model().v1() {
            return Err(format!(
                "{} base words for {} ids",
                step.base_words(),
                self.base.model().v1()
            ));
        }
        if self.numeric.is_some() {
            return Err("the computation reads stand once in the order".into());
        }
        // above the open vocabulary, below the steps on the complete distribution
        let placed = PlacedStep {
            rows: false,
            reads: Vec::new(),
            name: "numeric_read".into(),
            from: "prediction/numeric_read/below".into(),
            to: "prediction/numeric_read".into(),
            op: super::steps::StepOperator::Numeric(step.clone()),
        };
        self.order.insert(self.complete, placed);
        self.numeric_at = Some(self.complete);
        self.complete += 1;
        self.numeric = Some(step);
        self.policy = Some(policy);
        Ok(self)
    }

    /// What a Token edit is checked against ([`super::edit_request`]); `None` without a token graph.
    pub(super) fn token_edit_bounds(&self) -> Option<super::edit_request::TokenBounds> {
        let tg = self.base.token_graph_ref()?;
        Some(super::edit_request::TokenBounds {
            end: self.base.model().end() as u32,
            spelled: self.spell.as_ref().map(|s| s.vocab().unk),
            open_from: tg.sentence(),
        })
    }

    /// Value reads computed so far (derivations run), for diagnostics.
    pub fn numeric_reads(&self) -> usize {
        self.reads
    }

    /// Size of the vocabulary the session predicts (extended when spelling is on).
    pub fn n_vocab(&self) -> usize {
        match &self.spell {
            Some(s) => s.vocab().len(),
            None => self.base.model().v1(),
        }
    }
    /// The graph writes the steps applied when the last word was accepted: the Entity nodes added and the edges
    /// added or replaced, in order (empty when no step wrote).
    pub fn last_writes(&self) -> &crate::cycle::AppliedWrites {
        &self.written
    }
    /// The stages' kinds, in stack order (the open vocabulary as "spell").
    pub fn stage_kinds(&self) -> Vec<&'static str> {
        let stages = self.order[..self.below].iter().filter(|s| !s.rows);
        let mut k: Vec<&'static str> = stages.map(|s| s.op.kind()).collect();
        if self.spell.is_some() {
            k.push("spell");
        }
        if self.numeric.is_some() {
            k.push("numeric_read");
        }
        k
    }
    pub fn base(&self) -> &StorySession<M> {
        &self.base
    }
    pub fn spell(&self) -> Option<&SpellStep> {
        self.spell.as_deref()
    }
    /// The spellings the document remembers, with their occurrence counts, in first-seen order: read from the
    /// spelled words' Token nodes.
    pub fn remembered(&self) -> Vec<(String, usize)> {
        (self.spell.as_ref()).map_or(Vec::new(), |s| s.remembered(&self.doc.graph()))
    }
    fn has_slots(&self) -> bool {
        self.slot_config().is_some()
    }
    /// The slot memory's configuration, if the stack has a slot read.
    pub(super) fn slot_config(&self) -> Option<&crate::slots::SlotConfig> {
        (self.order.iter()).find_map(|s| match &s.op {
            super::steps::StepOperator::Slots(x) => Some(x.config()),
            _ => None,
        })
    }
    /// The slot memory of the stack as it stands on the document's graph (every key and its slots, in key
    /// order), if the stack has a slot read.
    pub fn slot_entries(
        &self,
    ) -> Option<Vec<(u32, std::collections::BTreeMap<u32, crate::slots::Fact>)>> {
        self.has_slots()
            .then(|| crate::slots::SlotView::of(&self.doc.graph()).entries())
    }

    /// The traces of the values the stages above the open vocabulary emitted, in order.
    pub fn traces(&self) -> Vec<&super::ValueTrace> {
        self.traces.iter().collect()
    }

    /// The word stream read so far (with stages above the open vocabulary).
    pub fn words(&self) -> Vec<String> {
        match &self.numeric {
            Some(n) => n.words(&self.doc.graph()).to_vec(),
            None => Vec::new(),
        }
    }

    /// The word stream read afresh from every Token node, without the numeric read's derived index: what
    /// [`ComposedSession::words`] equals (a check of the index).
    pub fn words_rebuilt(&self) -> Vec<String> {
        match &self.numeric {
            Some(n) => n.words_rebuilt(&self.doc.graph()),
            None => Vec::new(),
        }
    }
    /// The document's shared state.
    pub fn document(&self) -> &Document {
        &self.doc
    }
    /// True inside a spelled word.
    pub fn spelling(&self) -> bool {
        self.spelling.is_some()
    }
    /// Ids pushed so far.
    pub fn pushed(&self) -> usize {
        self.pushed
    }

    /// Whether a push failed after it began to change the session. The session then refuses
    /// every further push and prediction: its parts may no longer describe the same document.
    /// (An id refused by the checks before that changes nothing, and the session goes on.)
    pub fn broken(&self) -> bool {
        self.incomplete
    }

    fn usable(&self) -> Result<(), String> {
        match self.incomplete {
            false => Ok(()),
            true => Err(BROKEN.into()),
        }
    }

    /// The stack's distribution over the base vocabulary at the current position: the base
    /// model's, then every stage in order.
    pub fn base_log_probs(&mut self) -> Result<Vec<f64>, String> {
        self.usable()?;
        let start = self.transition_start();
        let out = self.transition(|s| s.stack_log_probs())?;
        self.commit(Transition::Read(ReadKind::Base), start);
        Ok(out)
    }

    /// Drops every distribution computed at the current position (the stack's, the rows its steps keep, and the open
    /// vocabulary's): each was read from the graph as it stood, so a word accepted or a graph edit makes them stale,
    /// and the next read computes them again from the graph.
    pub(super) fn forget_position(&mut self) {
        self.cache = None;
        self.kept.clear();
        self.extended = None;
    }

    fn stack_log_probs(&mut self) -> Result<Vec<f64>, String> {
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
        let (tokens, width) = (self.max_tokens as u64, lp.len() as u64);
        let held: u64 = rows.iter().map(|r| r.1.len() as u64).sum();
        let al = self.allowance;
        let limits = super::steps::StepLimits {
            // every Token and the position; a slot read also the memory's Entity nodes (at most two per word)
            max_nodes_read: al.nodes_per_token * tokens + 2,
            max_held: al.held_per_token * tokens
                + al.held_per_row_value * held
                + al.held_per_width * width,
        };
        let mut costs = self.step_costs.get();
        // a distribution a later step reads by name is kept as it stands when it is made
        let mut kept = Vec::new();
        super::steps::keep(&self.order, &mut kept, super::steps::BASE, &lp);
        {
            let g = &mut self.doc.graph_mut();
            let below = 0..self.below;
            let account = (limits, &mut costs);
            lp = super::steps::run(
                g,
                t,
                &self.order,
                below,
                &rows,
                &mut kept,
                lp,
                account,
                None,
            )?;
        }
        self.step_costs.set(costs);
        self.kept = kept;
        self.cache = Some(lp.clone());
        Ok(lp)
    }

    /// The distribution below the stages above the open vocabulary.
    fn below_top(&mut self) -> Result<Vec<f64>, String> {
        if let Some(c) = &self.extended {
            return Ok(c.clone());
        }
        // inside a spelled word the base distribution is the one cached at its SPELL (the step does not read it)
        let lp = self.stack_log_probs()?;
        let Some(at) = self.spell_at else {
            return Ok(lp);
        };
        let width = self.spell.as_ref().map_or(lp.len(), |s| s.vocab().len()) as u64;
        let tokens = self.max_tokens as u64;
        let al = self.allowance;
        let limits = super::steps::StepLimits {
            // every Token, and the nodes of the word being spelled (fewer than the ids)
            max_nodes_read: al.nodes_per_token_in_word * tokens + 2,
            max_held: al.held_per_width * width,
        };
        let mut costs = self.step_costs.get();
        let g = &mut self.doc.graph_mut();
        let (t, account) = (&self.cycle_types, (limits, &mut costs));
        let out = super::steps::run(
            g,
            t,
            &self.order,
            at..at + 1,
            &[],
            &mut Vec::new(),
            lp,
            account,
            None,
        )?;
        self.step_costs.set(costs);
        self.extended = Some(out.clone());
        Ok(out)
    }

    /// The steps' read phase at the current word start, outside a distribution (a push): the step chain's own
    /// [`super::steps::make_reads`] over [`Self::read_range`], the same phase [`ComposedSession::next_log_probs`] runs
    /// inside the chain. Each read is made once per word start (the policy's `begin` is not called again); a refusal
    /// writes nothing of the read (the frame's quantity mentions are document state and stay). True when it wrote.
    /// The word start's read as a push makes it when it was not asked for ([`Self::make_reads`]), committed as its own
    /// transition when it wrote ([`ReadKind::WordStart`]: it stays made whatever the id turns out to be, and a refused
    /// read keeps the frame's mentions it wrote). What a replay runs for that transition.
    pub(super) fn word_start_read(&mut self) -> Result<bool, String> {
        let start = self.transition_start();
        let made = self.make_reads();
        if self.doc.graph().len() > start.0 {
            let refused = made.is_err();
            self.commit(Transition::Read(ReadKind::WordStart { refused }), start);
        }
        made
    }

    fn make_reads(&mut self) -> Result<bool, String> {
        let range = self.read_range();
        let Some(policy) = self.policy.as_mut() else {
            return Ok(false);
        };
        let mut reads = super::steps::StepReads {
            policy: policy.as_mut(),
            every: self.derive_every,
            made: 0,
        };
        let wrote =
            super::steps::make_reads(&mut self.doc.graph_mut(), &self.order, range, &mut reads);
        let made = reads.made;
        self.count_reads(made);
        wrote
    }

    /// The steps whose read phase the session makes: the numeric step's (none without one). The one range both the
    /// chain's run (next_log_probs, whose transform covers the same step) and a read at push use, so the two make the
    /// same reads; [`super::steps::make_reads`] checks that no step outside it has a read phase.
    fn read_range(&self) -> std::ops::Range<usize> {
        self.numeric_at.map_or(0..0, |at| at..at + 1)
    }

    /// Counts `made` reads and logs the read they kept.
    fn count_reads(&mut self, made: usize) {
        self.reads += made;
        if made > 0 {
            self.log_read();
        }
    }

    /// The next id's log-probabilities over the session's vocabulary.
    pub fn next_log_probs(&mut self) -> Result<Vec<f64>, String> {
        self.usable()?;
        let start = self.transition_start();
        let out = self.transition(|s| s.read_next())?;
        self.commit(Transition::Read(ReadKind::Next), start);
        Ok(out)
    }

    fn read_next(&mut self) -> Result<Vec<f64>, String> {
        let lp = self.below_top()?;
        if self.numeric_at.is_none() {
            return self.at_end(lp);
        }
        let range = self.read_range();
        let (tokens, width) = (self.max_tokens as u64, lp.len() as u64);
        let al = self.allowance;
        let limits = super::steps::StepLimits {
            max_nodes_read: al.nodes_per_token_in_word * tokens + 2,
            max_held: al.held_per_width * width,
        };
        let mut costs = self.step_costs.get();
        let mut made = 0;
        let out = {
            let g = &mut self.doc.graph_mut();
            let (t, account) = (&self.cycle_types, (limits, &mut costs));
            // the read phase (address, select, write) and the transform, in one run of the step chain
            let mut reads = (self.policy.as_mut()).map(|p| super::steps::StepReads {
                policy: p.as_mut(),
                every: self.derive_every,
                made: 0,
            });
            let out = super::steps::run(
                g,
                t,
                &self.order,
                range,
                &[],
                &mut Vec::new(),
                lp,
                account,
                reads.as_mut(),
            );
            made += reads.map_or(0, |r| r.made);
            out
        };
        // a read written before the chain refused is counted (F1, #190 review): the count is the graph's reads
        self.count_reads(made);
        let out = out?;
        self.step_costs.set(costs);
        self.at_end(out)
    }

    /// The steps at the end of the order, on the complete distribution `lp`: at a word start only (inside a
    /// spelled-out word they are silent).
    fn at_end(&mut self, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        let t = &self.cycle_types;
        if self.spelling() || self.complete == self.order.len() {
            return Ok(lp);
        }
        let rows = self.position_rows();
        let mut kept = self.kept.clone();
        let (tokens, width) = (self.max_tokens as u64, lp.len() as u64);
        let held: u64 = (rows.iter().chain(&kept)).map(|r| r.1.len() as u64).sum();
        let al = self.allowance;
        let limits = super::steps::StepLimits {
            // every Token and the position; a slot read also the memory's Entity nodes (at most two per word)
            max_nodes_read: al.nodes_per_token * tokens + 2,
            max_held: al.held_per_token * tokens
                + al.held_per_row_value * held
                + al.held_per_width * width,
        };
        let mut costs = self.step_costs.get();
        let g = &mut self.doc.graph_mut();
        let end = self.complete..self.order.len();
        let account = (limits, &mut costs);
        let out = super::steps::run(g, t, &self.order, end, &rows, &mut kept, lp, account, None);
        self.step_costs.set(costs);
        out
    }

    /// Row `name` of the pending position, as the distribution steps read it: one of the block's rows
    /// (`block.x`, `block.base`, `block.read.<source>`) or a distribution a step reads by name
    /// ([`PlacedStep::reads`]). `None`: the position has no such row. Read-only: it computes what
    /// [`ComposedSession::next_log_probs`] would and writes nothing.
    pub fn position_row(&mut self, name: &str) -> Result<Option<Vec<f64>>, String> {
        self.usable()?;
        let start = self.transition_start();
        self.transition(|s| s.stack_log_probs())?;
        self.commit(Transition::Read(ReadKind::Row(name.to_string())), start);
        Ok((self.pending_rows().into_iter())
            .find(|r| r.0 == name)
            .map(|r| r.1))
    }

    /// The pending position's rows for a step placed at the end or settling a word: the block's rows and the
    /// kept distributions.
    fn pending_rows(&self) -> Vec<(String, Vec<f64>)> {
        let mut rows = self.position_rows();
        rows.extend(self.kept.iter().cloned());
        rows
    }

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

    fn scored(&mut self, tok: u32, origin: Option<Mode>) -> Result<f64, String> {
        self.admissible(tok, origin)?;
        let lp = self.next_log_probs()?;
        let x = *lp
            .get(tok as usize)
            .ok_or_else(|| format!("token {tok} outside the vocabulary 0..{}", lp.len()))?;
        self.append(tok, origin)?;
        Ok(x)
    }

    /// Whether `tok` may be pushed now (in range, valid in the open vocabulary's mode, and, when
    /// it reaches the base story session, accepted there: within its limit and with room in its
    /// token graph, so an open region or a spent shared budget refuses it before anything
    /// changes).
    fn admissible(&self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        self.usable()?;
        crate::readout::rows::token_origin(origin)?;
        super::steps::accepts(&self.order, origin)?;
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
                let v = s.vocab();
                // a spelled word is written on the graph as it is spelled, in its own region: no id of one is
                // taken while the caller holds a region open (it would be written inside that region)
                let regions = self.doc.graph().open_regions();
                if let Some(open) = &self.spelling {
                    if regions != open.depth {
                        return Err(
                            "an id of a spelled word while a region is open inside it".into()
                        );
                    }
                    let empty = s.prefix(&self.doc.graph(), open.goal).0.is_empty();
                    if tok == v.eow_id() && !empty {
                        // the base story session cannot be asked while the word's region is open: it was
                        // asked at SPELL, and nothing outside the region has changed since
                        return open.room.clone();
                    } else if v.char_symbol(tok).is_some() {
                        None
                    } else {
                        return Err(format!(
                            "token {tok} is not a character or EOW inside a spelled word"
                        ));
                    }
                } else if (tok as usize) < v.base {
                    Some(tok)
                } else if tok == v.spell_id() {
                    if regions > 0 {
                        return Err(
                            "SPELL while a region is open: a spelled word has its own".into()
                        );
                    }
                    s.room(&self.doc.graph())?;
                    None
                } else {
                    return Err(format!("token {tok} outside a spelled word"));
                }
            }
        };
        match base_tok {
            Some(b) => (self.base.check_push(b as usize)).map_err(|e| e.to_string()),
            None => Ok(()),
        }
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
    /// ([`super::SpellStep::room`]).
    pub fn push_unscored(&mut self, tok: u32) -> Result<(), String> {
        self.append(tok, None)
    }

    /// [`ComposedSession::push_unscored`] of an id `origin` produced. A spelled word is one base
    /// token: its origin is the last of its ids' that was not observed, and observed only if
    /// all were.
    pub fn push_unscored_from(&mut self, tok: u32, origin: Mode) -> Result<(), String> {
        self.append(tok, Some(origin))
    }

    fn append(&mut self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        self.admissible(tok, origin)?;
        self.transition(|s| s.append_admitted(tok, origin))
    }

    /// [`Self::append`] once its checks passed.
    fn append_admitted(&mut self, tok: u32, origin: Option<Mode>) -> Result<(), String> {
        let start = self.transition_start();
        let pending = self.numeric_push(tok, origin)?;
        self.extended = None;
        let base_tok = match self.spell.is_some() {
            false => Some(tok),
            true => self.push_spell(tok, origin)?,
        };
        // a spelled value begins: the read's posterior weight is kept on the word's Goal
        if let (Some(w), Some(open)) = (pending.as_ref().and_then(|p| p.posterior), &self.spelling)
        {
            let mut g = self.doc.graph_mut();
            let e = |e: qlm_wgraph::StateError| format!("the numeric read's state: {e:?}");
            let t = (g.types.get(super::numeric_step::NUMERIC_POSTERIOR))
                .ok_or("the numeric read's posterior type is not declared")?;
            g.set_dense(open.goal, t, &[w]).map_err(e)?;
        }
        self.incomplete = true;
        self.pushed += 1;
        self.word_stated |= !origin.is_some_and(super::numeric_step::author::produced);
        self.word_any_origin |= origin.is_some();
        self.word_origin = match (self.word_origin, origin) {
            (Some(w), None | Some(Mode::Observed)) => Some(w),
            (_, o) => o,
        };
        if let Some(b) = base_tok {
            let origin = self.word_origin.take();
            let author = super::numeric_step::author::word(
                std::mem::take(&mut self.word_stated),
                std::mem::take(&mut self.word_any_origin),
                origin.filter(|&m| super::numeric_step::author::produced(m)),
            );
            // A spelled word ends: its rows for its Token are taken and its region goes, before any other step
            // settles. The other steps write rows on the newest Token as they settle, and nothing outside a
            // region can be written while it is open.
            let mut spelled = Vec::new();
            if let (Some(s), Some(open)) = (&self.spell, self.spelling.take()) {
                let mut g = self.doc.graph_mut();
                spelled.extend(crate::cycle::Operator::settle(&**s, &g, open.goal, b)?);
                g.discard_region(&open.region)
                    .map_err(|e| format!("{e:?}"))?;
            }
            // what the steps write on this word's Token, from the graph before the word is on it
            self.written = Default::default();
            // (the steps that read the position's rows first, in order; then those that read the graph alone)
            let with_rows = |s: &&PlacedStep| s.rows;
            let settled = match (self.order.iter().filter(with_rows)).any(super::steps::settles) {
                true => {
                    self.stack_log_probs()?;
                    let rows = self.pending_rows();
                    let steps: Vec<&PlacedStep> = self.order.iter().filter(with_rows).collect();
                    let g = &mut self.doc.graph_mut();
                    super::steps::settle(g, &self.order, &steps, &rows, b)?
                }
                false => Vec::new(),
            };
            let mut settled = settled;
            for step in self.order[..self.below].iter().filter(|s| !s.rows) {
                if super::steps::settles(step) {
                    let g = &mut self.doc.graph_mut();
                    settled.extend(super::steps::settle(g, &self.order, &[step], &[], b)?);
                }
            }
            settled.extend(spelled);
            match origin {
                None => self.base.push_unscored(b as usize),
                Some(m) => self.base.push_unscored_from(b as usize, m),
            }
            .map_err(|e| e.to_string())?;
            self.doc.push(b)?;
            if !settled.is_empty() {
                let mut g = self.doc.graph_mut();
                let token = *g
                    .token_nodes()
                    .last()
                    .ok_or("a pushed word has no Token node")?;
                self.written = super::steps::write(&mut g, token, &settled)?;
            }
            if let (Some(_), Some(a)) = (&self.numeric, author) {
                // who wrote the word, on its Token: a later saying over it is produced only if every word was
                let mut g = self.doc.graph_mut();
                let token = *g
                    .token_nodes()
                    .last()
                    .ok_or("a pushed word has no Token node")?;
                let t = g.types.id(super::numeric_step::WORD_AUTHOR);
                g.set_attr(token, t, super::numeric_step::author::encode(a))
                    .map_err(|e| format!("the word's author: {e:?}"))?;
            }
            if let (Some(n), Some(p)) = (&self.numeric, pending) {
                n.settle(&mut self.doc.graph_mut(), p)?;
            }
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

    /// Runs transition `body` (after its checks). A refusal that wrote no node outside a committed transition leaves
    /// the session as it was (the transitions refuse before they write; a read made inside a push is committed on its
    /// own). A failure after an uncommitted node was written ends the session (it refuses every
    /// later read, push and edit): those nodes are in no committed transition, so the session could no longer be
    /// reconstructed from its log.
    fn transition<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let (before, logged) = (self.doc.graph().len(), self.log.len());
        let out = body(self);
        let committed_to = match self.log.len() > logged {
            true => self.log.last().map_or(before, |c| c.nodes.end),
            false => before,
        };
        if out.is_err() && self.doc.graph().len() > committed_to {
            self.incomplete = true;
        }
        out
    }

    /// Where a transition starts: the number of nodes and of Token nodes on the graph.
    fn transition_start(&self) -> (usize, usize) {
        let g = self.doc.graph();
        (g.len(), g.token_nodes().len())
    }

    /// Commits `transition`, which started at `start` ([`Self::transition_start`]), to the session's log.
    pub(super) fn commit(&mut self, transition: Transition, start: (usize, usize)) {
        let end = self.doc.graph().len().max(start.0);
        self.log.push(super::reconstruct::Committed {
            transition,
            nodes: start.0..end,
            tokens_before: start.1,
        });
    }

    /// The current reconstruction epoch: node ids the graph gives now are of it ([`super::reconstruct::Epoch`]).
    pub fn epoch(&self) -> super::reconstruct::Epoch {
        self.epochs.current()
    }

    /// Sets whether the computation reads derive at every word start, committed as a transition when it changes.
    pub(super) fn set_derive_every(&mut self, every: bool) {
        if self.derive_every != every {
            let start = self.transition_start();
            self.derive_every = every;
            self.commit(Transition::DeriveEvery(every), start);
        }
    }

    /// The type names the composition's operators declare they write: derived state, which a reconstruction
    /// regenerates ([`super::reconstruct::category`]).
    pub fn derived_types(&self) -> Vec<String> {
        (self.order.iter())
            .flat_map(|s| s.op.derived_types())
            .collect()
    }

    /// The committed transitions, in order ([`super::reconstruct`]).
    pub fn transitions(&self) -> impl Iterator<Item = &Transition> {
        self.log.iter().map(|c| &c.transition)
    }

    /// The setting a replay of this session must share that is not in its recipe: the story's admission policy
    /// (stateless configuration; whether the computation reads derive at every word start is in the log:
    /// [`Transition::DeriveEvery`]).
    pub(super) fn with_settings_of(self, live: &Self) -> Self {
        match live.base.admission() {
            Some(a) => self.with_admission(a.clone()),
            None => self,
        }
    }

    /// Takes `side`, a reconstruction of this session, in place of it: the session becomes `side`, keeping its own
    /// records (the scored history and the sources).
    pub(super) fn adopt(&mut self, mut side: Self) {
        side.epochs = {
            let (lg, sg) = (self.document().graph(), side.document().graph());
            let (lk, sk) = (
                super::reconstruct::KeyMap::of(&lg, &self.log),
                super::reconstruct::KeyMap::of(&sg, &side.log),
            );
            self.epochs.advanced(&lg, &lk, &sk)
        };
        // records of what the session emitted (never rewritten): the scored history and the values said
        side.base.set_history(self.base.history().to_vec());
        side.traces = std::mem::take(&mut self.traces);
        side.sources = std::mem::take(&mut self.sources);
        side.step_costs.set(self.step_costs.get());
        *self = side;
    }

    /// A fault injected at transition `at` of a reconstruction ([`Self::inject_reconstruction_fault`]).
    pub(super) fn inject(&self, _at: usize) -> Result<(), super::reconstruct::ReconstructError> {
        #[cfg(feature = "reconstruct-fault")]
        if self.fault == Some(_at) {
            return Err(super::reconstruct::ReconstructError::Injected { at: _at });
        }
        Ok(())
    }

    /// Makes the next reconstruction fail at transition `at` (`None`: no fault). A test hook, built only with the
    /// feature `reconstruct-fault`.
    #[cfg(feature = "reconstruct-fault")]
    pub fn inject_reconstruction_fault(&mut self, at: Option<usize>) {
        self.fault = at;
    }

    /// The computation reads take `tok`: the read of this word start is made if it was not (so a document
    /// pushed without reading holds the same reads as one that was read), then the read advances with the
    /// distribution below it here, where the id reads it.
    fn numeric_push(&mut self, tok: u32, origin: Option<Mode>) -> Result<Option<Pending>, String> {
        let Some(n) = self.numeric.clone() else {
            return Ok(None);
        };
        // refused before anything changes: the read's state must fit, whatever the id turns out to end
        n.room(&self.doc.graph())?;
        if self.word_start_read()? {
            // the read took room on the graph: the id is checked again, so it is refused whole (the read of the
            // word start stays made, as if it had been asked for) rather than part-way
            self.admissible(tok, origin)?;
        }
        let needs = n.needs_below(&self.doc.graph(), tok);
        let below = match needs {
            true => self.below_top()?,
            // not read for this id: any row of the right width
            false => vec![0.0; self.n_vocab()],
        };
        self.incomplete = true;
        let p = n.advance(&mut self.doc.graph_mut(), tok, &below, &mut self.traces)?;
        Ok(Some(p))
    }

    /// The open vocabulary's push: the base token to push next, if any. SPELL opens the word's region on the
    /// document graph; a character adds its node there.
    fn push_spell(&mut self, tok: u32, origin: Option<Mode>) -> Result<Option<u32>, String> {
        let s = self.spell.clone().expect("spell");
        let v = s.vocab();
        if let Some(open) = &self.spelling {
            if tok == v.eow_id() {
                return Ok(Some(v.unk));
            }
            self.incomplete = true;
            s.push_symbol(&mut self.doc.graph_mut(), open.goal, tok, origin)?;
            return Ok(None);
        }
        if tok != v.spell_id() {
            return Ok(Some(tok));
        }
        let lp = self.stack_log_probs()?;
        let room = (self.base.check_push(v.unk as usize)).map_err(|e| e.to_string());
        self.incomplete = true;
        let left = self.max_tokens - self.pushed;
        let (region, goal) = s.begin(&mut self.doc.graph_mut(), &lp, origin, left)?;
        let depth = self.doc.graph().open_regions();
        self.spelling = Some(Spelling {
            region,
            goal,
            room,
            depth,
        });
        Ok(None)
    }
}

/// The word being spelled: its region of the document graph and its Goal node there, and whether the base
/// story session had room for one more word when it began (asked then: it cannot be asked while the region is
/// open, and nothing outside the region changes before the word ends).
struct Spelling {
    region: qlm_wgraph::Region,
    goal: NodeId,
    room: Result<(), String>,
    /// How many regions were open once the word's was: its own is the innermost while this holds.
    depth: usize,
}
