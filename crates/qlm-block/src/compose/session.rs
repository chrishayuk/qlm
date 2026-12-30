//! The composed session: the model's story session and the stages in order, behind one `next_log_probs` / `push`
//! interface.

use super::document::Document;
use super::reconstruct::{ReadKind, Transition};
use super::steps::PlacedStep;
use crate::model::Model;
use crate::state::NodeId;
use crate::state::StateBudgets;
use crate::story::{StorySession, UNTRACKED};
use crate::token_graph::BLOCK_PREFIX;
use std::ops::Deref;

mod evidence;
pub use evidence::{
    DecisionRecord, EvidenceRefusal, Family, PositionEvidence, ReadEvidence, ValueTerm,
};
mod log;
mod push;
mod reads;
mod token;

/// One document run through a composition (see the module docs of [`super`]).
pub struct ComposedSession<M: Deref<Target = Model> + Clone> {
    base: StorySession<M>,
    /// The order: every step of the session, as it is applied. `order[..below]` are the stages and the steps among them
    /// (their result is one distribution per position, cached); `order[below..]` apply to the complete distribution.
    order: Vec<PlacedStep>,
    below: usize,
    /// The steps whose word-start reads the session makes ([`super::steps::read_place`]).
    reads_at: std::ops::Range<usize>,
    max_tokens: usize,
    /// The coefficients of each application's physical limits (the caller's; see [`StepAllowance`]).
    allowance: super::steps::StepAllowance,
    pushed: usize,
    /// The stack's distribution at the current position, once computed.
    cache: Option<Vec<f64>>,
    /// The earlier distributions of the pending position that steps read by name ([`PlacedStep::reads`]);
    /// they belong to `cache` and are dropped with it.
    kept: super::steps::Kept,
    /// The graph writes applied when the last word was accepted (for traces and replay).
    written: crate::cycle::AppliedWrites,
    /// The document's shared state: tokens and working graph.
    doc: Document,
    /// Set from a push's first change until it completes, and by any read or push that fails after its checks
    /// ([`Self::transition`]): the session then refuses every later read, push and edit (a terminal state, not
    /// semantic state: no reconstruction runs on such a session).
    pub(super) incomplete: bool,
    /// The cycle's types on the document's graph.
    cycle_types: crate::cycle::CycleTypes,
    step_costs: std::cell::Cell<super::steps::StepCosts>,
    /// For the record: where the composition comes from.
    sources: Sources,
    /// The caller's edits of the working graph, in order ([`super::graph_edit`]).
    pub(super) graph_edits: Vec<super::graph_edit::GraphEdit>,
    /// The committed transitions, in order, with what each created ([`super::reconstruct`]).
    pub(super) log: Vec<super::reconstruct::Committed>,
    /// How node ids carry across the reconstructions this session adopted ([`super::reconstruct::Epochs`]).
    pub(super) epochs: super::reconstruct::Epochs,
    /// How the session was made: what every reconstruction of it builds from (the one construction path).
    pub(super) recipe: std::rc::Rc<super::reconstruct::Recipe<M>>,
    /// How deep the request in progress is nested (a scored push holds its read and its push): only the outermost
    /// request rolls back a failure ([`Self::transition`]).
    pub(super) depth: u32,
    /// A reconstruction fault to inject at a transition (tests, feature `test-support`).
    #[cfg(feature = "test-support")]
    pub(super) fault: Option<usize>,
    /// Makes the next graph edit's marking fail after the edit was applied (tests, feature `test-support`).
    #[cfg(feature = "test-support")]
    pub(super) mark_fault: bool,
    /// How many replays this session ran (tests, feature `test-support`).
    #[cfg(feature = "test-support")]
    pub(super) replays: std::cell::Cell<usize>,
}

/// What a composed session's record says of the parts the model's id does not cover.
#[derive(Clone, Default)]
pub(crate) struct Sources {
    /// The model whose composition it is.
    pub composition: Option<String>,
    /// How offered capabilities are executed: `"none"` or `"unchecked"`.
    pub acquired_execution: &'static str,
}

/// Graph nodes a pushed token may bring with it (its Token, and the reads and Results it can start).
pub const NODES_PER_TOKEN: usize = 4;

/// The refusal of every read, push and edit once the session has ended: a failed request could not be rolled back to
/// its committed transitions (an engine fault, never a valid input's: a step that panicked mid-request, or a replay of
/// the committed transitions that was refused). Every other failure is rolled back, and the session goes on.
pub const BROKEN: &str = "the session ended: a failed request could not be rolled back (an engine fault): start a new session";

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
    /// A session over `base` with the steps `order` applied in order (each a step of the cycle), over a document on the
    /// working graph the base story session writes its Token nodes into ([`Document::with_token_nodes`]); it must be
    /// empty; at most `max_tokens` ids are pushed. Crate-private: a session is made by its composition's recipe
    /// ([`super::Composition::session`]), the one construction path, so every session can be reconstructed.
    pub(crate) fn with_order(
        base: StorySession<M>,
        order: Vec<PlacedStep>,
        max_tokens: usize,
        doc: Document,
        recipe: std::rc::Rc<super::reconstruct::Recipe<M>>,
    ) -> Result<Self, String> {
        if !std::rc::Rc::ptr_eq(&base.token_graph().graph(), &doc.shared()) {
            return Err("the document and its base story session need one graph".into());
        }
        let cycle_types = crate::cycle::CycleTypes::declare_in(
            &mut crate::state::TypedWrite::direct(&mut doc.graph_mut()),
        )
        .map_err(|e| format!("cycle declaration: {e:?}"))?;
        let below = order.len();
        super::steps::check(&order, &[below])?;
        // a stage may read at a word start (the clause read writes its choice there); its
        // reads are made before the stages run (`read_recorded`)
        // Only the graph writer has a base-word read contract. Preserve refusal
        // for arbitrary placed operators.
        for (at, step) in order.iter().enumerate() {
            if !matches!(step.op, super::steps::StepOperator::Clauses(_)) {
                super::steps::refuse_reads(std::slice::from_ref(step), at)
                    .map_err(|e| e.to_string())?;
            }
        }
        let reads_at = super::steps::read_place(&order).map_err(|e| e.to_string())?;
        let allowance = super::steps::needed(&order, None);
        Ok(ComposedSession {
            base,
            below,
            reads_at,
            order,
            max_tokens,
            allowance,
            pushed: 0,
            cache: None,
            kept: Vec::new(),
            written: Default::default(),
            doc,
            incomplete: false,
            cycle_types,
            step_costs: Default::default(),
            sources: Sources {
                composition: None,
                acquired_execution: "none",
            },
            graph_edits: Vec::new(),
            log: Vec::new(),
            epochs: Default::default(),
            recipe,
            depth: 0,
            #[cfg(feature = "test-support")]
            fault: None,
            #[cfg(feature = "test-support")]
            mark_fault: false,
            #[cfg(feature = "test-support")]
            replays: Default::default(),
        })
    }

    /// The same (empty) session with `steps` at the end of its order: they apply to the complete distribution.
    pub(super) fn with_complete(mut self, steps: Vec<PlacedStep>) -> Result<Self, String> {
        super::steps::refuse_reads(&steps, self.order.len()).map_err(|e| e.to_string())?;
        self.order.extend(steps);
        super::steps::check(&self.order, &[self.below])?;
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

    pub(super) fn with_sources(mut self, sources: Sources) -> Self {
        self.sources = sources;
        self
    }

    /// What produced this session's results: [`StorySession::record`], and the parts a model's id does not cover:
    /// `composition`, the id of the model it was read from (`"untracked"` if the caller gave it: the record then does
    /// not identify the run); and `acquired_execution`, how the capabilities it offers are executed (`"none"`: it offers
    /// none; `"unchecked"`: on their declared domains alone). `interventions` ([`super::graph_edit::RECORD_KEY`]) lists
    /// the caller's graph edits, and is present only when there were any.
    pub fn record(&self) -> serde_json::Value {
        let mut r = self.base.record();
        let s = &self.sources;
        r["composition"] = s.composition.as_deref().unwrap_or(UNTRACKED).into();
        r["acquired_execution"] = s.acquired_execution.into();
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

    /// What a Token edit is checked against ([`super::edit_request`]).
    pub(super) fn token_edit_bounds(&self) -> super::edit_request::TokenBounds {
        super::edit_request::TokenBounds {
            end: self.base.model().end() as u32,
            open_from: self.base.token_graph().sentence(),
        }
    }

    /// Size of the vocabulary the session predicts.
    pub fn n_vocab(&self) -> usize {
        self.base.model().v1()
    }
    /// The graph writes the steps applied when the last word was accepted, in order (empty when no step wrote): the
    /// nodes and Entity nodes added, the edges added, replaced or removed, the attributes set, and the rows set (each
    /// settlement's rows on the word's Token).
    ///
    /// **It is not every write a push makes.** Written directly, outside the write list and not recorded here:
    /// - each operator's `prepare` rows on the newest Token (`steps::prepare`; the copy read's projection row);
    /// - what a stage's word-start read links from the newest Token (the clause read's choice).
    ///
    /// An audit or edit harness must not treat this record as the whole of a push.
    pub fn last_writes(&self) -> &crate::cycle::AppliedWrites {
        &self.written
    }
    /// The stages' kinds, in stack order.
    pub fn stage_kinds(&self) -> Vec<&'static str> {
        let stages = self.order[..self.below].iter().filter(|s| !s.rows);
        stages.map(|s| s.op.kind()).collect()
    }
    pub fn base(&self) -> &StorySession<M> {
        &self.base
    }
    /// The acquired occurrence policy, when present.
    pub(super) fn occurrence_read(&self) -> Option<&crate::occurrence::Form> {
        self.order.iter().find_map(|s| match &s.op {
            super::steps::StepOperator::Occurrences(x) => Some(x.as_ref()),
            _ => None,
        })
    }
    /// The document's shared state.
    pub fn document(&self) -> &Document {
        &self.doc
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

    /// The stack's distribution at the current position: the base
    /// model's, then every stage in order.
    pub fn base_log_probs(&mut self) -> Result<Vec<f64>, String> {
        self.usable()?;
        let start = self.transition_start();
        let out = self.transition(|s| s.stack_log_probs())?;
        self.commit(Transition::Read(ReadKind::Base), start);
        Ok(out)
    }

    /// Drops every distribution computed at the current position (the stack's and the rows its steps keep): each was read from the graph as it stood, so a word accepted or a graph edit makes them stale,
    /// and the next read computes them again from the graph.
    pub(super) fn forget_position(&mut self) {
        self.cache = None;
        self.kept.clear();
    }
}

#[cfg(test)]
mod integrity_tests;
