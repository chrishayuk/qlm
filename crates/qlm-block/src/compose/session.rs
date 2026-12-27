//! The composed session: the model's story session, the stages in order, the open vocabulary,
//! and the stages above it, behind one `next_log_probs` / `push` interface.

use super::document::Document;
use super::numeric::ReadPolicy;
use super::numeric_step::NumericStep;
use super::reconstruct::{ReadKind, Transition};
use super::steps::PlacedStep;
use super::SpellStep;
use crate::model::Model;
use crate::story::{StoryAdmission, StorySession, UNTRACKED};
use crate::token_graph::BLOCK_PREFIX;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Mode, StateBudgets};
use std::ops::Deref;

mod derived;
mod evidence;
pub use derived::{Derived, Key, Ledger, Use};
pub use evidence::{
    DecisionRecord, EvidenceRefusal, Family, PositionEvidence, ReadEvidence, ValueTerm,
};
mod invoke_rows;
mod log;
mod push;
mod reads;
mod spell;
mod token;
pub use invoke_rows::{InvokeRowsConfig, RowPositions};

use std::sync::Arc;

/// One document run through a composition (see the module docs of [`super`]).
pub struct ComposedSession<M: Deref<Target = Model> + Clone> {
    base: StorySession<M>,
    /// The order: every step of the session, as it is applied. `order[..below]` stand below the open
    /// vocabulary (their result is one distribution per position, cached); then the open vocabulary's step
    /// (`spell_at`) and the steps with a word-start read (`reads_at`: the computation reads); `order[complete..]`
    /// apply to the complete distribution, at a word start only.
    order: Vec<PlacedStep>,
    below: usize,
    spell_at: Option<usize>,
    /// The steps whose word-start reads the session makes ([`super::steps::read_place`]).
    reads_at: std::ops::Range<usize>,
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
    kept: super::steps::Kept,
    /// The graph writes applied when the last word was accepted (for traces and replay).
    written: crate::cycle::AppliedWrites,
    /// The graph writes the last read phase applied through the one write routine (the selector's choice, the offer
    /// edge), under the ids they have on the document graph.
    read_written: crate::cycle::AppliedWrites,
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
    /// Which kept results were built, reused and dropped ([`Ledger`]): counts only.
    derived: Ledger,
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
    /// How deep the request in progress is nested (a scored push holds its read and its push): only the outermost
    /// request rolls back a failure ([`Self::transition`]).
    pub(super) depth: u32,
    /// A reconstruction fault to inject at a transition (tests, feature `reconstruct-fault`).
    #[cfg(feature = "reconstruct-fault")]
    pub(super) fault: Option<usize>,
    /// Makes the next graph edit's marking fail after the edit was applied (tests, feature `reconstruct-fault`).
    #[cfg(feature = "reconstruct-fault")]
    pub(super) mark_fault: bool,
    /// How many replays this session ran (tests, feature `reconstruct-fault`).
    #[cfg(feature = "reconstruct-fault")]
    pub(super) replays: std::cell::Cell<usize>,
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

/// An admission policy given after the session's first push ([`ComposedSession::with_admission`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionAfterPush {
    /// The ids pushed when it was given.
    pub pushed: usize,
}

impl std::fmt::Display for AdmissionAfterPush {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "an admission policy after {} pushed ids: set it before the first push",
            self.pushed
        )
    }
}

impl std::error::Error for AdmissionAfterPush {}

/// The refusal of every read, push and edit once the session has ended: a failed request could not be rolled back to
/// its committed transitions (an engine fault, never a valid input's: a step that panicked mid-request, or a replay of
/// the committed transitions that was refused). Every other failure is rolled back, and the session goes on.
pub const BROKEN: &str = "the session ended: a failed request could not be rolled back (an engine fault): start a new session";

/// The record's key for the reconstruction epoch (present once a reconstruction was adopted).
pub const RECORD_EPOCH: &str = "epoch";
/// Nodes and edges beyond those of the pushed tokens (a document's own fixed nodes).
pub const DOCUMENT_SPARE: usize = 16;
/// The effect roles a composed session's cycle types are interned with ([`crate::cycle::CycleTypes::intern`]): one, the
/// subject. Every cycle over a session's graph interns the same, so no type name is new.
pub const SESSION_EFFECT_ROLES: usize = 1;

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
    /// a session is made by its composition's recipe ([`super::Composition::session`]), the one construction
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
        let cycle_types = crate::cycle::CycleTypes::declare_in(
            &mut qlm_wgraph::TypedWrite::direct(&mut doc.graph_mut()),
            SESSION_EFFECT_ROLES,
        )
        .map_err(|e| format!("cycle declaration: {e:?}"))?;
        let below = order.len();
        super::steps::check(&order, &[below])?;
        // a stage below the open vocabulary may read at a word start (the clause read writes its choice there); its
        // reads are made before the stages run (`read_recorded`)
        // Only the graph writer has a base-word read contract. Preserve refusal
        // for arbitrary placed operators, including under a spelling region.
        for (at, step) in order.iter().enumerate() {
            if !matches!(step.op, super::steps::StepOperator::Clauses(_)) {
                super::steps::refuse_reads(std::slice::from_ref(step), at)
                    .map_err(|e| e.to_string())?;
            }
        }
        let reads_at = super::steps::read_place(&order).map_err(|e| e.to_string())?;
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
        let allowance = super::steps::needed(&order, None);
        Ok(ComposedSession {
            base,
            below,
            spell_at: spell.as_ref().map(|_| below),
            reads_at,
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
            allowance,
            pushed: 0,
            cache: None,
            kept: Vec::new(),
            written: Default::default(),
            read_written: Default::default(),
            word_origin: None,
            word_stated: false,
            word_any_origin: false,
            doc,
            incomplete: false,
            derive_every: false,
            cycle_types,
            step_costs: Default::default(),
            derived: Ledger::default(),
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
            depth: 0,
            #[cfg(feature = "reconstruct-fault")]
            fault: None,
            #[cfg(feature = "reconstruct-fault")]
            mark_fault: false,
            #[cfg(feature = "reconstruct-fault")]
            replays: Default::default(),
        })
    }

    /// The same (empty) session with `steps` at the end of its order: they apply to the complete distribution
    /// (above the open vocabulary and the computation reads), at a word start only.
    pub(super) fn with_complete(mut self, steps: Vec<PlacedStep>) -> Result<Self, String> {
        super::steps::refuse_reads(&steps, self.order.len()).map_err(|e| e.to_string())?;
        self.order.extend(steps);
        super::steps::check(&self.order, &[self.below, self.complete])?;
        Ok(self)
    }

    /// What the distribution steps have cost so far: logical work and physical cost, kept apart.
    pub fn step_costs(&self) -> super::steps::StepCosts {
        self.step_costs.get()
    }

    /// Which of the results the session keeps for its position were built, reused and dropped so far, and what
    /// the ones kept now were built from. A count: it charges nothing and no admission reads it.
    pub fn derived(&self) -> Ledger {
        self.derived
    }

    /// The key of a result `steps` of the order make from the session as it stands.
    pub(super) fn derived_key(&self, steps: std::ops::Range<usize>) -> Key {
        let ids = self.order[steps].iter().map(|s| s.op.operator().content());
        Key::of(ids, self.pushed, self.graph_edits.len())
    }

    /// The key of the occurrence relation as the session's steps ask for it now.
    pub(super) fn runs_key(&self) -> Key {
        let asking = self.order.iter().map(|s| s.op.operator());
        let ids = asking
            .filter(|op| op.occurrences().is_some())
            .map(|op| op.content());
        Key::of(ids, self.pushed, self.graph_edits.len())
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

    /// Reserve work for a candidate evaluated beside the frozen parent.
    /// Placing it in the order would also change the parent predictions.
    pub(crate) fn with_candidate(mut self, candidate: &dyn crate::cycle::Operator) -> Self {
        self.allowance = super::steps::needed(&self.order, Some(candidate));
        self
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
    /// with its origin. The composed stages take no policy: they read the whole document. The policy is part of the
    /// session's recipe: every reconstruction of it is made with it.
    /// Refused, typed, once an id was pushed: the policy is part of how the session's whole log is read, so it is
    /// set before the first push or not at all.
    pub fn with_admission(mut self, admission: StoryAdmission) -> Result<Self, AdmissionAfterPush> {
        if self.pushed > 0
            || self
                .log
                .iter()
                .any(|c| matches!(c.transition, Transition::Push { .. }))
        {
            return Err(AdmissionAfterPush {
                pushed: self.pushed,
            });
        }
        *self.recipe.admission.borrow_mut() = Some(admission.clone());
        self.base = self.base.with_admission(admission);
        Ok(self)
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
        if self.pending_relations().is_some() {
            // These bounds describe execution. They do not confer evidence of
            // acquisition or a checked capability execution contract.
            let calls = self
                .order
                .iter()
                .filter_map(|s| match &s.op {
                    super::steps::StepOperator::Invocation(op) => Some(op.declaration()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            r["graph_calls"] = serde_json::json!({"contract":"graph-calls/1","uses":calls});
        }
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
    pub(super) fn with_numeric(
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
        self.complete += 1;
        self.reads_at = super::steps::read_place(&self.order).map_err(|e| e.to_string())?;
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
    /// The graph writes the steps applied when the last word was accepted, in order (empty when no step wrote): the
    /// nodes and Entity nodes added, the edges added, replaced or removed, the attributes set, and the rows set (each
    /// settlement's rows on the word's Token, and a spelled word's Goal, symbol nodes and rows while it is spelled).
    ///
    /// **It is not every write a push makes.** Written directly, outside the write list and not recorded here:
    /// - each operator's `prepare` rows on the newest Token (`steps::prepare`; the copy read's projection row);
    /// - the read phase's rows on the newest Token (`NUMERIC_READ`, `NUMERIC_READ_KEY`, `NUMERIC_READ_BOOLEAN`), the
    ///   frame's quantity mentions (`frame_state`) and the Goal's `candidate` edges (`quantity::graph::link_candidates`);
    ///   the read's choice and offer edge are in [`Self::last_read_writes`].
    ///
    /// Routing these through the one write list is a dated follow-up (unification-2 review, R4). Until then an audit
    /// or edit harness must not treat this record as the whole of a push.
    pub fn last_writes(&self) -> &crate::cycle::AppliedWrites {
        &self.written
    }
    /// The graph writes the last read phase that made a read applied through the one write routine: the numeric
    /// read's choice (the `asked` edge and the commit marks, [`crate::cycle::selection::commit`]) and its offer edge,
    /// in order, under the ids the read's region commit gave them.
    pub fn last_read_writes(&self) -> &crate::cycle::AppliedWrites {
        &self.read_written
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
    pub fn remembered(&self) -> Result<Vec<(String, usize)>, String> {
        (self.spell.as_ref()).map_or(Ok(Vec::new()), |s| s.remembered(&self.doc.graph()))
    }
    fn has_slots(&self) -> bool {
        self.slot_config().is_some()
    }
    /// The acquired occurrence policy, when present.
    pub(super) fn occurrence_read(&self) -> Option<&crate::occurrence::Form> {
        self.order.iter().find_map(|s| match &s.op {
            super::steps::StepOperator::Occurrences(x) => Some(x.as_ref()),
            _ => None,
        })
    }
    /// The slot memory's configuration, if the stack has a slot read.
    pub(super) fn slot_config(&self) -> Option<&crate::slots::SlotConfig> {
        (self.order.iter()).find_map(|s| match &s.op {
            super::steps::StepOperator::Slots(x) => Some(x.config()),
            _ => None,
        })
    }
    /// The live versions each slot of the stack's slot read keeps, if it has one.
    /// The stack's slot read, if it has one.
    pub(super) fn slot_step(&self) -> Option<&super::SlotStep> {
        (self.order.iter()).find_map(|s| match &s.op {
            super::steps::StepOperator::Slots(x) => Some(&**x),
            _ => None,
        })
    }
    /// The slot memory of the stack as it stands on the document's graph (every key and its slots, in key
    /// order), if the stack has a slot read.
    pub fn slot_entries(
        &self,
    ) -> Result<
        Option<Vec<(u32, std::collections::BTreeMap<u32, crate::slots::Fact>)>>,
        crate::slots::SlotWriteError,
    > {
        self.has_slots()
            .then(|| crate::slots::SlotView::of(&self.doc.graph()).entries())
            .transpose()
    }

    /// The traces of the values the stages above the open vocabulary emitted, in order.
    pub fn traces(&self) -> Vec<&super::ValueTrace> {
        self.traces.iter().collect()
    }

    /// The word stream read so far (with stages above the open vocabulary).
    pub fn words(&self) -> Result<Vec<String>, String> {
        match &self.numeric {
            Some(n) => n.words(&self.doc.graph()),
            None => Ok(Vec::new()),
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
    pub(crate) fn pending_relations(&self) -> Option<(usize, &[String])> {
        let super::steps::StepOperator::Invocation(first) = &self.order.first()?.op else {
            return None;
        };
        Some((self.max_tokens - self.pushed, first.frames()))
    }
    pub(crate) fn invocation_order(&self) -> &[PlacedStep] {
        &self.order
    }
    /// Ids pushed so far.
    pub fn pushed(&self) -> usize {
        self.pushed
    }

    /// Whether the session has ended ([`BROKEN`]): a failed request could not be rolled back (an engine fault). Every
    /// other failed read, push or edit is rolled back to the committed transitions, and the session goes on.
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
        self.derived.dropped(Derived::Stack);
        self.forget_extended();
    }

    /// Drops the open vocabulary's distribution alone: an id of a spelled word changes the prefix it was read at.
    pub(super) fn forget_extended(&mut self) {
        self.extended = None;
        self.derived.dropped(Derived::Extended);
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

#[cfg(test)]
mod derived_tests;
#[cfg(test)]
mod integrity_tests;
