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

mod build;
mod config;
pub mod control_edit;
mod document;
pub mod edit_request;
pub mod edit_route;
mod evidence;
pub mod form_edit;
mod generate;
pub mod graph_edit;
pub mod holder_edit;
mod numeric;
mod numeric_config;
mod numeric_step;
mod question;
pub mod read_log;
pub mod reconstruct;
mod rules;
mod sections;
pub mod selects_edit;
mod session;
pub mod slot_edit;
mod slot_step;
pub mod source;
mod spell_step;
mod steps;
mod trace;

pub use config::{identity_from_json, identity_to_json, IdentityPolicy, MISSING_IDENTITY};
pub use config::{
    ComposeConfig, ExactMixConfig, MaskEvidenceConfig, SlotRulesConfig, SlotStageConfig,
    SpellStageConfig, StageConfig, TopStageConfig, MISSING_MAX_VERSIONS, NONPOSITIVE_MAX_VERSIONS,
    UNK_WITHOUT_SPELL, UNK_WITHOUT_SPELL_MISSING, VERSION,
};
pub use document::Document;
pub use evidence::{evidence_config, mask_term, MaskEvidence, MASK_EVIDENCE_SEMANTICS};
pub use generate::Stop;
pub use numeric::{
    kept_per_read, offered_nodes, BooleanData, EndPrior, NumericData, NumericReadConfig,
    QuestionKey, ReadPolicy, ReadTerms, NUMERIC_KEPT,
};
pub use numeric_config::{numeric_read_max_work, NumericConfigError, NUMERIC_READ_MAX_EXPANSIONS};
pub use numeric_step::author;
pub use numeric_step::{
    AddressEstimator, AddressTable, CandidateEvidence, CandidateTerms, EvidenceCaps, Features,
    InvokeCandidate, InvokeRead, InvokeRow, NoTerms, ReadBack, RowCap, RowsRefusal,
    ADDRESS_FAMILIES, KINDS,
};
pub use numeric_step::{
    MentionTypes, NumericStep, MENTIONS, NUMERIC_ANSWERED, NUMERIC_CONTINUES, NUMERIC_OFFER,
    NUMERIC_POSTERIOR, NUMERIC_READ, NUMERIC_STEP_SEMANTICS, SAID_AUTHOR, SEGMENT, WORD_AUTHOR,
};
pub use numeric_step::{
    HISTORY_REFUSED, NUMERIC_READ_BOOLEAN, NUMERIC_READ_KEY, ROOM_REFUSED, UNSUPPORTED_REFUSED,
};
pub use question::QuestionSpan;
pub use rules::SlotRules;
/// The family of the distributions on a position: every name of it starts with this.
pub const PREDICTION_PREFIX: &str = "prediction/";

pub use session::{
    AdmissionAfterPush, ComposedSession, DecisionRecord, EvidenceRefusal, Family, InvokeRowsConfig,
    PositionEvidence, ReadEvidence, RowPositions, ValueTerm, BROKEN, RECORD_EPOCH,
    SESSION_EFFECT_ROLES,
};
pub use slot_step::{
    SlotStep, SLOT_CLOCK, SLOT_CONDITION, SLOT_FOCUS, SLOT_LAST, SLOT_READ, SLOT_STEP_SEMANTICS,
};
pub use spell_step::{
    spell_word, SpellStep, SPELL_KEY, SPELL_LENGTH, SPELL_NEXT, SPELL_QUERY, SPELL_STEP_SEMANTICS,
    SPELL_SYMBOL,
};
pub use steps::{
    order_of, steps_of, Entry, PlacedStep, StepAllowance, StepCosts, StepLimits, StepOperator,
    StepReads, BASE as STEPS_BASE,
};
pub use trace::{Node, ReadRecord, ValueTrace};

use crate::exact::ExactMemory;
use crate::execution_contracts::ExecutionContracts;
use crate::lexical::{FormLimits, Lexicon};
use crate::model::Model;
use crate::model_library::ModelLibrary;
use crate::quantity::scorer::{ScorerData, TemplateScorer};
use crate::route::Policy;
use crate::slots::SlotConfig;
use crate::spell::{CharNgram, SpellVocab};
use crate::token_graph;
use std::ops::Deref;
use std::sync::Arc;

/// The slot stage's data: classes and masks (in a [`SlotConfig`]; its read parameters are
/// replaced by the stage's configuration) and the learned read's tables.
#[derive(Clone, Debug)]
pub struct SlotData {
    pub slots: SlotConfig,
    pub tables: Arc<crate::slots::ResolvedRead>,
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
    graph_calls: Option<crate::invoke::scoped::language::GraphCalls>,
    config: ComposeConfig,
    data: ComposeData,
    vocab: Option<SpellVocab>,
    /// Size of the base vocabulary the data cover.
    v1: usize,
    /// Built once and shared by the sessions: the active gates, END weight,
    /// lexical index and configuration above the open vocabulary.
    numeric_read: Option<Arc<numeric_step::BoundRead>>,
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
    /// How its sessions resolve a word's lexical identity.
    lexicon: Lexicon,
    /// The caller's bounds on a session's forms; `None`: what its token limit can need.
    form_limits: Option<FormLimits>,
}

impl Composition {
    /// Bounds the lexical forms of every session made from here on ([`crate::lexical`]).
    pub fn with_form_limits(mut self, limits: FormLimits) -> Self {
        self.form_limits = Some(limits);
        self
    }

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
        if self.graph_calls.is_some() {
            return Err("graph calls do not support execution contracts".into());
        }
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
        if self.graph_calls.is_some() {
            return "unchecked";
        }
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
        if let Some(a) = data.numeric.as_ref().and_then(|d| d.address.as_ref()) {
            a.check(v1)?;
        }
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
        if config.end as usize >= v1 || config.unk.is_some_and(|u| u as usize >= v1) {
            return Err(format!(
                "end {} and unknown {:?} tokens must be inside the {v1} base ids",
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
        numeric_step::boolean_needs_memory(
            data.numeric.as_ref().is_some_and(|n| n.boolean.is_some()),
            has("slots"),
        )?;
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
                let unk = config.unk.ok_or(config::UNK_WITHOUT_SPELL_MISSING)?;
                let v = SpellVocab::new(v1, unk, s.symbols.clone(), s.fallback)?;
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
        let numeric_read = config
            .top
            .first()
            .map(|TopStageConfig::Numeric(cfg)| {
                let words = data.words.as_ref().expect("checked");
                let ids = words
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i as u32 != end)
                    .map(|(i, w)| (w.clone(), i as u32))
                    .collect();
                numeric_step::BoundRead::new(
                    words.clone(),
                    Arc::new(ids),
                    cfg,
                    data.numeric.clone().expect("checked"),
                )
                .map(Arc::new)
            })
            .transpose()?;
        let top = (config.top.iter())
            .map(|t| match t {
                TopStageConfig::Numeric(c) => Arc::new(c.clone()),
            })
            .collect();
        let lexicon = Lexicon::Rows {
            unknown: config.unk,
        };
        let c = Composition {
            graph_calls: None,
            config,
            data,
            vocab,
            v1,
            numeric_read,
            top,
            evidence,
            exact_mix,
            slot_step,
            spell_step,
            capabilities,
            contracts: None,
            checkpoint: None,
            lexicon,
            form_limits: None,
        };
        // the order's sequences are chains, and what a step reads by name is made before it
        let (below, complete) = c.order();
        let cut = below.len();
        steps::check(&[below, complete].concat(), &[cut])?;
        Ok(c)
    }

    /// The name of the distribution a stage of kind `kind` makes (for a step that reads it by name).
    pub fn stage_output(kind: &str) -> String {
        format!("{PREDICTION_PREFIX}{kind}")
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
                from: format!("{PREDICTION_PREFIX}{}/below", s.kind()),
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
}
