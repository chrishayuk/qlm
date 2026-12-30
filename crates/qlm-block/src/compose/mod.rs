//! **Compose.** A native composition of the engine's own story session with the composable sources above the block, run
//! as one session over the model's vocabulary (its words and END).
//!
//! - **Stages** are steps of the cycle ([`steps`]): each transforms the next-token log-probabilities reading the
//!   document's working graph, and writes there what it decides when a word is accepted.
//! - **Configuration** ([`ComposeConfig`]): the stages' order and coefficients. **Data** ([`ComposeData`]): the tables
//!   and masks each stage reads (the exact-context memory, the evidence mask).
//!
//! [`Composition`] holds configuration and data (shared by its sessions); [`Composition::session`]
//! starts a document over a model.
//!
//! The slot memory, the spelled vocabulary and the numeric read were retired on 2026-12-30: a model that lists one is
//! refused by name ([`crate::sections::RETIRED`]) and runs from its archive (docs/release/retirement.md).
//!
//! **Transitional.** Every stage is a step of the engine's cycle (`StepOperator`). What remains transitional is the
//! fixed list of stage kinds that a model's stages name. Do not grow new stage kinds or Python wrapper layers on it.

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
pub mod reconstruct;
mod sections;
pub mod selects_edit;
mod session;
pub mod source;
mod steps;

pub use config::{ComposeConfig, ExactMixConfig, MaskEvidenceConfig, StageConfig};
pub use document::Document;
pub use evidence::{evidence_config, mask_term, MaskEvidence, MASK_EVIDENCE_SEMANTICS};
pub use generate::Stop;
/// The family of the distributions on a position: every name of it starts with this.
pub const PREDICTION_PREFIX: &str = "prediction/";

pub use session::{
    ComposedSession, DecisionRecord, EvidenceRefusal, Family, PositionEvidence, ReadEvidence,
    ValueTerm, BROKEN, RECORD_EPOCH,
};
pub use steps::{
    order_of, steps_of, Entry, PlacedStep, StepAllowance, StepCosts, StepLimits, StepOperator,
    BASE as STEPS_BASE,
};

use crate::exact::ExactMemory;
use crate::execution_contracts::ExecutionContracts;
use crate::lexical::Lexicon;
use crate::model::Model;
use crate::model_library::ModelLibrary;
use crate::route::Policy;
use crate::token_graph;
use std::ops::Deref;
use std::sync::Arc;

/// The data the stages read, each present when its stage is configured.
#[derive(Clone, Debug, Default)]
pub struct ComposeData {
    pub exact: Option<Arc<ExactMemory>>,
    /// The mask evidence term's mask (over the base vocabulary).
    pub evidence_mask: Option<Arc<Vec<bool>>>,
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
    /// Size of the vocabulary the data cover.
    v1: usize,
    /// The mask evidence term (configuration and mask), built once.
    evidence: Option<Arc<MaskEvidence>>,
    /// The exact memory with its mixture as a step's operator, built (and its content id taken) once.
    exact_mix: Option<Arc<crate::exact::ExactMixStep>>,
    /// The model's capability library ([`Sections::capabilities`]): every session writes its Capability nodes.
    capabilities: Option<Arc<ModelLibrary>>,
    /// The execution contracts its capabilities are held to ([`Sections::execution_contracts`]).
    contracts: Option<Arc<ExecutionContracts>>,
    /// The id of the saved model it was read from, for a session's record.
    saved_as: Option<String>,
    /// How its sessions resolve a word's lexical identity.
    lexicon: Lexicon,
}

impl Composition {
    /// Names the saved model this composition was read from, unchanged, for the record of its
    /// sessions ([`ComposedSession::record`]). Whoever opened the model says so; nothing here
    /// checks it.
    pub fn of_model(mut self, id: &str) -> Self {
        self.saved_as = Some(id.to_string());
        self
    }

    /// The composition of a model with execution contracts (already checked against its library). Graph calls have none.
    pub fn with_execution_contracts(
        mut self,
        contracts: ExecutionContracts,
    ) -> Result<Self, String> {
        if self.graph_calls.is_some() {
            return Err("graph calls do not support execution contracts".into());
        }
        self.contracts = Some(Arc::new(contracts));
        Ok(self)
    }

    /// The execution contracts its capabilities are held to, if any.
    pub fn execution_contracts(&self) -> Option<&Arc<ExecutionContracts>> {
        self.contracts.as_ref()
    }

    /// How its sessions run the capabilities they offer to a call, for a session's record: `"none"` (they offer none) or
    /// `"unchecked"`.
    pub fn acquired_execution(&self) -> &'static str {
        match self.graph_calls {
            Some(_) => "unchecked",
            None => "none",
        }
    }

    /// Check the data against the configuration: every configured stage has its data, every
    /// table covers the same base vocabulary of V1 ids, and the special tokens are inside it.
    /// Data for a stage that is not configured is refused (it would be silently unused).
    pub fn new(config: ComposeConfig, data: ComposeData, v1: usize) -> Result<Self, String> {
        Self::new_with(config, data, v1, None)
    }

    /// As [`Composition::new`], over the model's capability library: each session writes one Capability node per library
    /// entry into its document graph ([`ModelLibrary::write_nodes`]).
    pub fn new_with(
        config: ComposeConfig,
        data: ComposeData,
        v1: usize,
        capabilities: Option<Arc<ModelLibrary>>,
    ) -> Result<Self, String> {
        config.check()?;
        if config.end as usize >= v1 {
            return Err(format!("the end token {} must be inside the {v1} ids", config.end));
        }
        let has = |k: &str| config.stages.iter().any(|s| s.kind() == k);
        let pairs = [
            ("exact_log_linear", data.exact.is_some()),
            ("mask_evidence", data.evidence_mask.is_some()),
        ];
        for (k, present) in pairs {
            let wanted = has(k);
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
        let lexicon = Lexicon::Rows { unknown: None };
        let c = Composition {
            graph_calls: None,
            config,
            data,
            v1,
            evidence,
            exact_mix,
            capabilities,
            contracts: None,
            saved_as: None,
            lexicon,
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

    /// The order as a session applies it: the stages, each a step of the cycle, with the steps among them, and then the
    /// steps at the end.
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
                Entry::End => open = true,
                Entry::Step(s) if open => complete.push(s),
                Entry::Step(s) => below.push(s),
            }
        }
        (below, complete)
    }

    pub fn config(&self) -> &ComposeConfig {
        &self.config
    }

    pub fn data(&self) -> &ComposeData {
        &self.data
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
