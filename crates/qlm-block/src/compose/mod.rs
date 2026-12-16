//! **Compose.** A native composition of the engine's own story session with the composable
//! sources beside the block, run as one session over one (optionally extended) vocabulary:
//!
//! ```text
//!  base model          stages over the base vocabulary, in configured order         open vocabulary
//!  StorySession   ->   exact_log_linear -> mask_evidence -> slots           ->   spell
//!  (sentence block,    (ExactMemory,      (MaskEvidence:    (SlotStep +          (SpellStep:   
//!   story read and      log-linear mix)    g_new / g_old     SlotRules: the        SPELL, EOW,
//!   story memory)                          over a mask)      learned read)         characters)
//!
//!  above the open vocabulary:         -> numeric_read (NumericStep: the Boolean read over the
//!                                        slot memory, the value read over the quantity state)
//! ```
//!
//! - **Stages** over the base vocabulary (V1: words and END) are steps of the cycle ([`steps`]): each transforms
//!   the next-token log-probabilities reading the document's working graph, and writes there what it decides
//!   when a word is accepted. The open vocabulary sits on top: it extends the vocabulary and pushes the base's
//!   unknown token at the end of a spelled word.
//! - **The computation reads** ([`NumericStep`]) are a step above the open vocabulary: they act on the extended
//!   vocabulary and read the word stream (from the Token nodes: base words by their text, spelled words
//!   assembled) and the slot memory below; their offers and state are on the working graph, and their
//!   derivation policy is pluggable ([`ReadPolicy`]).
//! - **Configuration** ([`ComposeConfig`]): the stages' order, coefficients and rule settings,
//!   a plain struct with a JSON form. **Data** ([`ComposeData`]): the tables and masks each
//!   stage reads (the exact-context memory, the evidence mask, the slot classes and masks with
//!   the read tables, the character n-gram), supplied by the research layer.
//! - **Decisions** the slot memory leaves to its caller are made by generic rules over that data
//!   ([`SlotRules`]); the engine holds no word lists.
//!
//! [`Composition`] holds configuration and data (shared by its sessions); [`Composition::session`]
//! starts a document over a model.
//!
//! **Transitional.** This module (a fixed list of stage kinds, each with its own per-mechanism
//! session, composed in a configured order) is a transitional implementation. The graph-native
//! convergence will replace it with the stages as steps of the engine's own cycle, qualified
//! with parity against this module (bit-identical distributions on the frozen candidates); until
//! then it is the native reference for them. Do not grow new stage kinds or Python wrapper
//! layers on it; see DESIGN.md's status of the architecture (current, transitional, target).
//!
//! Reference: `q-lm-arch/v6/numread.py` (with `v6/boolread.py`) over `v6/openvocab.py` over `v6/state.py` over `v6/entcons.py` over
//! `v6/ngram.py` over `v6/engine_candidate.py` (the frozen candidates `nr7-em` and `ov-st-mix4em`).

mod config;
mod document;
mod evidence;
mod generate;
mod numeric;
mod numeric_config;
mod numeric_step;
mod question;
mod rules;
mod sections;
mod session;
mod slot_step;
mod spell_step;
mod steps;
mod trace;

pub use config::{
    ComposeConfig, ExactMixConfig, MaskEvidenceConfig, SlotRulesConfig, SlotStageConfig,
    SpellStageConfig, StageConfig, TopStageConfig, VERSION,
};
pub use document::Document;
pub use evidence::{evidence_config, mask_term, MaskEvidence, MASK_EVIDENCE_SEMANTICS};
pub use generate::Stop;
pub use numeric::{
    kept_per_read, offered_nodes, BooleanData, NumericData, NumericReadConfig, QuestionKey,
    ReadPolicy, NUMERIC_KEPT,
};
pub use numeric_step::{
    AddressEstimator, AddressTable, Features, InvokeCandidate, InvokeRead, InvokeRow,
    ADDRESS_FAMILIES, KINDS,
};
pub use numeric_step::{
    MentionTypes, NumericStep, MENTIONS, MENTION_IS, NUMERIC_ANSWERED, NUMERIC_CONTINUES,
    NUMERIC_OFFER, NUMERIC_POSTERIOR, NUMERIC_READ, NUMERIC_STEP_SEMANTICS, SAID_PRODUCED, SEGMENT,
};
pub use numeric_step::{NUMERIC_READ_BOOLEAN, NUMERIC_READ_KEY};
pub use question::QuestionSpan;
pub use rules::SlotRules;
pub use session::{ComposedSession, InvokeRowsConfig, RowPositions};
pub use slot_step::{
    SlotStep, SLOT_CONDITION, SLOT_FOCUS, SLOT_LAST, SLOT_READ, SLOT_STEP_SEMANTICS,
};
pub use spell_step::{
    spell_word, SpellStep, SPELL_KEY, SPELL_LENGTH, SPELL_NEXT, SPELL_QUERY, SPELL_STEP_SEMANTICS,
    SPELL_SYMBOL,
};
pub use steps::{
    order_of, steps_of, Entry, PlacedStep, StepAllowance, StepCosts, StepLimits, StepOperator,
    BASE as STEPS_BASE,
};
pub use trace::{Node, ReadRecord, ValueTrace};

use crate::exact::ExactMemory;
use crate::execution_contracts::ExecutionContracts;
use crate::model::Model;
use crate::model_library::ModelLibrary;
use crate::quantity::scorer::{ScorerData, TemplateScorer};
use crate::route::Policy;
use crate::slots::{ReadTables, SlotConfig};
use crate::spell::{CharNgram, SpellVocab};
use crate::story::{StoryLimits, StorySession};
use crate::token_graph;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

/// The slot stage's data: classes and masks (in a [`SlotConfig`]; its read parameters are
/// replaced by the stage's configuration) and the learned read's tables.
#[derive(Clone, Debug)]
pub struct SlotData {
    pub slots: SlotConfig,
    pub tables: Arc<ReadTables>,
}

/// The data the stages read, each present when its stage is configured.
#[derive(Clone, Debug, Default)]
pub struct ComposeData {
    pub exact: Option<Arc<ExactMemory>>,
    /// The mask evidence term's mask (over the base vocabulary).
    pub evidence_mask: Option<Arc<Vec<bool>>>,
    pub slots: Option<SlotData>,
    pub char_ngram: Option<Arc<CharNgram>>,
    /// The base vocabulary's words in id order (the word stream of stages above the open
    /// vocabulary).
    pub words: Option<Arc<Vec<String>>>,
    /// The computation reads' data (stage numeric_read).
    pub numeric: Option<NumericData>,
    /// Scores the numeric read's derivations where a session is given no policy.
    pub scorer: Option<Arc<ScorerData>>,
    /// The order: the configuration's stages and the distribution steps among them, as they are applied
    /// (empty: the stages alone, in the configuration's order).
    pub order: Vec<Entry>,
}

/// Configuration and data of a composition; [`Composition::session`] runs documents over it.
#[derive(Clone, Debug)]
pub struct Composition {
    config: ComposeConfig,
    data: ComposeData,
    vocab: Option<SpellVocab>,
    /// Size of the base vocabulary the data cover.
    v1: usize,
    /// Built once and shared by the sessions: the base words' index (the end token is no word a
    /// read can say), and the stages above the open vocabulary's settings.
    word_index: Option<Arc<HashMap<String, u32>>>,
    top: Vec<Arc<NumericReadConfig>>,
    /// The mask evidence term (configuration and mask), built once.
    evidence: Option<Arc<MaskEvidence>>,
    /// The exact memory with its mixture as a step's operator, built (and its content id taken) once.
    exact_mix: Option<Arc<crate::exact::ExactMixStep>>,
    /// The slot read as a step's operator, built once.
    slot_step: Option<Arc<SlotStep>>,
    /// The open vocabulary as a step's operator, built once.
    spell_step: Option<Arc<SpellStep>>,
    /// The model's capability library (a checkpoint's `capabilities` section): the numeric read's
    /// capabilities resolve in it, and every session writes its Capability nodes.
    capabilities: Option<Arc<ModelLibrary>>,
    /// The execution contracts its capabilities are held to (a checkpoint's `execution_contracts` section).
    /// `None`: the capabilities it offers run unchecked.
    contracts: Option<Arc<ExecutionContracts>>,
    /// The checkpoint it was read from, for a session's record.
    checkpoint: Option<String>,
}

impl Composition {
    /// Names the checkpoint this composition was read from, unchanged, for the record of its
    /// sessions ([`ComposedSession::record`]). Whoever opened the checkpoint says so; nothing here
    /// checks it.
    pub fn of_checkpoint(mut self, id: &str) -> Self {
        self.checkpoint = Some(id.to_string());
        self
    }

    /// Holds every capability the numeric read offers to its execution contract in `contracts` (the checkpoint's
    /// section, already checked against the library). With contracts there is no unchecked capability: one the
    /// section gives no contract is refused here, never run on its declared domain instead.
    pub fn with_execution_contracts(
        mut self,
        contracts: ExecutionContracts,
    ) -> Result<Self, String> {
        for TopStageConfig::Numeric(c) in &mut self.config.top {
            for cap in &mut c.derive.capabilities {
                contracts.hold(cap)?;
            }
        }
        self.top = (self.config.top.iter())
            .map(|t| match t {
                TopStageConfig::Numeric(c) => Arc::new(c.clone()),
            })
            .collect();
        self.contracts = Some(Arc::new(contracts));
        Ok(self)
    }

    /// The execution contracts its capabilities are held to, if any.
    pub fn execution_contracts(&self) -> Option<&Arc<ExecutionContracts>> {
        self.contracts.as_ref()
    }

    /// How the capabilities its sessions offer are executed, for a session's record: `"none"` (it offers
    /// none), `"checked"` (each under its execution contract) or `"unchecked"`.
    pub fn acquired_execution(&self) -> &'static str {
        let mut caps = (self.top.iter())
            .flat_map(|c| &c.derive.capabilities)
            .peekable();
        if caps.peek().is_none() {
            "none"
        } else if caps.all(|c| c.contract.is_some()) {
            "checked"
        } else {
            "unchecked"
        }
    }

    /// Check the data against the configuration: every configured stage has its data, every
    /// table covers the same base vocabulary of V1 ids, and the special tokens are inside it.
    /// Data for a stage that is not configured is refused (it would be silently unused).
    pub fn new(config: ComposeConfig, data: ComposeData, v1: usize) -> Result<Self, String> {
        Self::new_with(config, data, v1, None)
    }

    /// As [`Composition::new`], over the model's capability library: every capability the numeric read
    /// offers must be in it (a composition without a library offers none), and each session writes one
    /// Capability node per library entry into its document graph ([`ModelLibrary::write_nodes`]).
    pub fn new_with(
        config: ComposeConfig,
        data: ComposeData,
        v1: usize,
        capabilities: Option<Arc<ModelLibrary>>,
    ) -> Result<Self, String> {
        config.check()?;
        for TopStageConfig::Numeric(c) in &config.top {
            for cap in &c.derive.capabilities {
                if capabilities.as_ref().and_then(|l| l.get(cap.id)).is_none() {
                    return Err(format!(
                        "numeric_read offers capability {} ({}), which is not in the model's library",
                        cap.id, cap.name
                    ));
                }
            }
        }
        if config.end as usize >= v1 || config.unk as usize >= v1 {
            return Err(format!(
                "end {} and unknown {} tokens must be inside the {v1} base ids",
                config.end, config.unk
            ));
        }
        let has = |k: &str| config.stages.iter().any(|s| s.kind() == k);
        let pairs = [
            ("exact_log_linear", data.exact.is_some()),
            ("mask_evidence", data.evidence_mask.is_some()),
            ("slots", data.slots.is_some()),
            ("spell", data.char_ngram.is_some()),
            ("numeric_read", data.numeric.is_some()),
            ("word stream", data.words.is_some()),
        ];
        for (k, present) in pairs {
            let wanted = match k {
                "spell" => config.spell.is_some(),
                "numeric_read" => config.top.iter().any(|t| t.kind() == k),
                "word stream" => !config.top.is_empty(),
                _ => has(k),
            };
            if wanted != present {
                return Err(if wanted {
                    format!("stage {k} is configured but has no data")
                } else {
                    format!("data for stage {k}, which is not configured")
                });
            }
        }
        if let Some(m) = &data.exact {
            if m.vocab() != v1 {
                return Err(format!(
                    "the exact memory covers {} ids, not {v1}",
                    m.vocab()
                ));
            }
        }
        if let Some(w) = &data.words {
            if w.len() != v1 {
                return Err(format!("{} base words for {v1} ids", w.len()));
            }
        }
        if data.numeric.as_ref().is_some_and(|n| n.boolean.is_some()) && !has("slots") {
            return Err("the Boolean read needs a slots stage below it".into());
        }
        if let Some(m) = &data.evidence_mask {
            if m.len() != v1 {
                return Err(format!(
                    "the evidence mask covers {} ids, not {v1}",
                    m.len()
                ));
            }
        }
        if !data.order.is_empty() {
            steps::check_order(&data.order, config.stages.len())?;
        }
        let evidence = (config.stages.iter())
            .find_map(|s| match s {
                StageConfig::Evidence(c) => Some(c),
                _ => None,
            })
            .map(|c| {
                let m = data.evidence_mask.as_ref().expect("checked above");
                MaskEvidence::new(c.clone(), m.clone(), config.end).map(Arc::new)
            })
            .transpose()?;
        let exact_mix = (config.stages.iter())
            .find_map(|s| match s {
                StageConfig::Exact(c) => Some(c),
                _ => None,
            })
            .map(|c| {
                let m = data.exact.clone().expect("checked above");
                crate::exact::ExactMixStep::new(m, c.clone()).map(Arc::new)
            })
            .transpose()?;
        for s in &config.stages {
            if let StageConfig::Slots(c) = s {
                let r = &c.rules;
                let toks = r.pronouns.iter().chain(&r.label).chain(&r.question);
                if let Some(t) = toks.into_iter().find(|&&t| t as usize >= v1) {
                    return Err(format!("slot rule token {t} outside the vocabulary"));
                }
            }
        }
        if let Some(d) = &data.slots {
            d.slots.check()?;
            d.tables.check()?;
            if d.slots.slot_of.len() != v1 {
                return Err(format!(
                    "the slot data cover {} ids, not {v1}",
                    d.slots.slot_of.len()
                ));
            }
        }
        let slot_step = (config.stages.iter())
            .find_map(|s| match s {
                StageConfig::Slots(c) => Some(c),
                _ => None,
            })
            .map(|c| {
                let d = data.slots.as_ref().expect("checked above");
                SlotStep::new(d.slots.clone(), d.tables.clone(), c, config.end).map(Arc::new)
            })
            .transpose()?;
        let spell_step = match &config.spell {
            Some(s) => {
                let v = SpellVocab::new(v1, config.unk, s.symbols.clone(), s.fallback)?;
                let ng = data.char_ngram.as_ref().expect("checked above");
                // validates the parameters and the n-gram against the alphabet
                Some(Arc::new(SpellStep::new(
                    v,
                    ng.clone(),
                    s.params,
                    s.max_words,
                )?))
            }
            None => None,
        };
        let vocab = spell_step.as_ref().map(|s| s.vocab().clone());
        let end = config.end;
        let word_index = data.words.as_ref().map(|w| {
            Arc::new(
                w.iter()
                    .enumerate()
                    .filter(|&(i, _)| i as u32 != end)
                    .map(|(i, w)| (w.clone(), i as u32))
                    .collect(),
            )
        });
        let top = (config.top.iter())
            .map(|t| match t {
                TopStageConfig::Numeric(c) => Arc::new(c.clone()),
            })
            .collect();
        let c = Composition {
            config,
            data,
            vocab,
            v1,
            word_index,
            top,
            evidence,
            exact_mix,
            slot_step,
            spell_step,
            capabilities,
            contracts: None,
            checkpoint: None,
        };
        // the order's sequences are chains, and what a step reads by name is made before it
        let (below, complete) = c.order();
        let cut = below.len();
        steps::check(&[below, complete].concat(), &[cut])?;
        Ok(c)
    }

    /// The name of the distribution a stage of kind `kind` makes (for a step that reads it by name).
    pub fn stage_output(kind: &str) -> String {
        format!("prediction/{kind}")
    }

    /// The order as a session applies it: the steps below the open vocabulary (the stages, each a step of the
    /// cycle, and the steps among them), and the steps on the complete distribution.
    fn order(&self) -> (Vec<PlacedStep>, Vec<PlacedStep>) {
        let stage = |i: usize| {
            let s = &self.config.stages[i];
            PlacedStep {
                rows: false,
                reads: Vec::new(),
                name: s.kind().into(),
                from: format!("prediction/{}/below", s.kind()),
                to: Self::stage_output(s.kind()),
                // on the cycle: each operator reads its state from the document's graph
                op: match s {
                    StageConfig::Exact(_) => {
                        StepOperator::ExactMix(self.exact_mix.clone().expect("checked"))
                    }
                    StageConfig::Evidence(_) => {
                        StepOperator::MaskEvidence(self.evidence.clone().expect("checked"))
                    }
                    StageConfig::Slots(_) => {
                        StepOperator::Slots(self.slot_step.clone().expect("checked"))
                    }
                },
            }
        };
        let listed = match self.data.order.is_empty() {
            true => steps::stages_only(self.config.stages.len()),
            false => self.data.order.clone(),
        };
        let (mut below, mut complete, mut open) = (Vec::new(), Vec::new(), false);
        for e in listed {
            match e {
                Entry::Stage(i) => below.push(stage(i)),
                Entry::OpenVocabulary => open = true,
                Entry::Step(s) if open => complete.push(s),
                Entry::Step(s) => below.push(s),
            }
        }
        (below, complete)
    }

    pub fn config(&self) -> &ComposeConfig {
        &self.config
    }

    /// The same composition with the numeric read's address table set (or removed): a derived model, rebuilt from
    /// its configuration and data over the same capability library. Refused without a numeric read.
    pub fn with_address(&self, address: Option<AddressTable>) -> Result<Composition, String> {
        let mut data = self.data.clone();
        let n = data
            .numeric
            .as_mut()
            .ok_or("with_address: the composition has no numeric read")?;
        n.address = address;
        Composition::new_with(
            self.config.clone(),
            data,
            self.v1,
            self.capabilities().cloned(),
        )
    }
    pub fn data(&self) -> &ComposeData {
        &self.data
    }
    /// The extended vocabulary (with the open vocabulary).
    pub fn vocab(&self) -> Option<&SpellVocab> {
        self.vocab.as_ref()
    }
    /// Size of the base vocabulary.
    pub fn v1(&self) -> usize {
        self.v1
    }
    /// The model's capability library, if the composition has one.
    pub fn capabilities(&self) -> Option<&Arc<ModelLibrary>> {
        self.capabilities.as_ref()
    }

    /// A document over `model` (its story session under `policy`), at most `max_tokens` ids.
    /// A composition with a numeric read needs [`Composition::session_with`] (its policy).
    pub fn session<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
    ) -> Result<ComposedSession<M>, String> {
        self.session_with(model, policy, max_tokens, None)
    }

    /// As [`Composition::session`], with the derivation policy of the numeric read; `None` uses the
    /// composition's own scorer ([`ComposeData::scorer`]).
    ///
    /// One graph per document: the base story session writes its Token and Sentence nodes (with
    /// their addressing and value rows) into the document's working graph, whose budgets cover
    /// them ([`crate::token_graph::budgets`]) beside the stages' state.
    pub fn session_with<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
        read_policy: Option<Box<dyn ReadPolicy>>,
    ) -> Result<ComposedSession<M>, String> {
        if model.v1() != self.v1 {
            return Err(format!(
                "the composition covers {} ids, the model {}",
                self.v1,
                model.v1()
            ));
        }
        if model.end() != self.config.end as usize {
            return Err(format!(
                "the composition's end token is {}, the model's {}",
                self.config.end,
                model.end()
            ));
        }
        let limits = StoryLimits { max_tokens };
        let end = self.config.end;
        // The document's working graph, shared with the stages that write state into it.
        /// Quantity mentions a pushed id may bring (one per token; a word of several number tokens is bounded by the
        /// fallback: a segment with no room is parsed for its read).
        const MENTIONS_PER_TOKEN: usize = 1;
        /// A mention's edges: from its Token, and to the Result it is.
        const EDGES_PER_MENTION: usize = 2;
        // The numeric read's offers: each read keeps its Goal, its records and every derived Result (an expired
        // Result stays as a node). The checkpoint's declared budget, or one read per pushed id over the widest frame.
        let mut budgets = session::document_budgets(max_tokens);
        for c in &self.top {
            let widest = (self.data.numeric.as_ref()).map_or(0, |n| n.lexicon.frame_window);
            let nodes = (c.max_offered)
                .unwrap_or(max_tokens.saturating_mul(numeric::kept_per_read(&c.derive, widest)));
            budgets.max_nodes = budgets.max_nodes.saturating_add(nodes);
            // per node: its links from the Goal and to what it consumed; per Token: the step's rows and edges
            let per_token = 2 + c.derive.depth + 1;
            budgets.max_edges = (budgets.max_edges)
                .saturating_add(nodes.saturating_mul(4))
                .saturating_add(max_tokens.saturating_mul(per_token));
            budgets.max_dense_values =
                (budgets.max_dense_values).saturating_add(max_tokens.saturating_mul(5));
            // the frame's quantity mentions (T3), written once: at most one node per token of a pushed word, with
            // its mentions edge and at most one identity edge
            budgets.max_nodes =
                (budgets.max_nodes).saturating_add(max_tokens.saturating_mul(MENTIONS_PER_TOKEN));
            budgets.max_edges = (budgets.max_edges)
                .saturating_add(max_tokens.saturating_mul(MENTIONS_PER_TOKEN * EDGES_PER_MENTION));
        }
        // One Capability node per library capability: the budget grows by exactly the library's size.
        if let Some(l) = &self.capabilities {
            budgets.max_nodes = budgets.max_nodes.saturating_add(l.len());
        }
        // The base story's Token and Sentence nodes and their rows.
        let tokens = token_graph::budgets(max_tokens, token_graph::row_width(&model));
        budgets = token_graph::add_budgets(budgets, tokens);
        // what the distribution steps keep on each Token node
        let (values, edges) = steps::token_room(steps::steps_of(&self.data.order));
        budgets.max_dense_values =
            (budgets.max_dense_values).saturating_add(max_tokens.saturating_mul(values));
        budgets.max_edges = budgets.max_edges.saturating_add(edges);
        if let Some(s) = &self.slot_step {
            let room = crate::cycle::Operator::token_room(&**s);
            budgets.max_edges = budgets.max_edges.saturating_add(room.1);
        }
        // the spelled words' rows on their Token nodes
        if let Some(s) = &self.spell_step {
            budgets.max_dense_values =
                (budgets.max_dense_values).saturating_add(s.document_room(max_tokens));
        }
        let graph = token_graph::model_graph(&model, budgets);
        if let Some(l) = &self.capabilities {
            l.write_nodes(&mut graph.borrow_mut())?;
        }
        let base = StorySession::on_graph_with(
            model,
            policy,
            limits,
            graph.clone(),
            self.data.exact.clone(),
        )?;
        let doc = Document::with_token_nodes(graph.clone());
        let (stages, complete) = self.order();
        let spell = self.spell_step.clone();
        let own_policy = (!self.top.is_empty()).then_some(read_policy.is_none());
        let mut read_policy = read_policy;
        let mut numeric = None;
        for c in &self.top {
            let base_words = self.word_index.clone().expect("checked");
            let own = || Some(Box::new(TemplateScorer::new(self.data.scorer.clone()?)) as _);
            let p: Box<dyn ReadPolicy> = (read_policy.take().or_else(own))
                .ok_or("the numeric read needs a derivation policy")?;
            let step = NumericStep::new(
                c.clone(),
                self.data.numeric.clone().expect("checked"),
                spell
                    .clone()
                    .expect("checked: the numeric read needs spell"),
                base_words,
                self.data.words.clone().expect("checked"),
                end,
                self.slot_step.is_some(),
            )?;
            numeric = Some((Arc::new(step), p));
        }
        if read_policy.is_some() {
            return Err("a derivation policy for a composition without a numeric read".into());
        }
        let sources = session::Sources {
            composition: self.checkpoint.clone(),
            own_policy,
            acquired_execution: self.acquired_execution(),
            contracts: (self.top.iter())
                .flat_map(|c| &c.derive.capabilities)
                .filter_map(|c| c.contract.as_ref().map(|p| p.id.to_string()))
                .collect(),
        };
        let session = ComposedSession::with_order(base, stages, spell, max_tokens, doc)?;
        let session = match numeric {
            Some((step, p)) => session.with_numeric(step, p)?,
            None => session,
        };
        Ok(session.with_complete(complete)?.with_sources(sources))
    }
}
