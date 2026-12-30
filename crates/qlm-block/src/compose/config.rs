//! The composition's configuration: which stages, in which order, with which coefficients and rule settings. It is made
//! from the sections of a saved model ([`super::Composition::from_sections`]) or by a fit.
//!
//! The configuration holds no tables and no masks: those are data ([`super::ComposeData`]).

use super::numeric::NumericReadConfig;
use crate::spell::SpellParams;

/// The exact-context memory's mixture ([`crate::exact::ExactMixStep`]).
pub use crate::exact::ExactMixConfig;

/// The mask evidence term ([`super::MaskEvidence`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MaskEvidenceConfig {
    /// Evidence for a masked token not yet seen in the document.
    pub g_new: f64,
    /// Evidence for a masked token already seen in the document.
    pub g_old: f64,
    /// The term acts once this many segments (end tokens) have completed.
    pub after_segments: usize,
}

/// The slot memory's read parameters and the decision rules' settings ([`super::SlotRules`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SlotStageConfig {
    pub recency: f64,
    pub rho: f64,
    pub carry: bool,
    pub consume: bool,
    pub rules: SlotRulesConfig,
}

/// The refusal of a declared version budget that is not a positive integer.
pub const NONPOSITIVE_MAX_VERSIONS: &str = "expected positive max_versions";

pub use crate::cycle::construct::IdentityPolicy;

/// Settings of the slot decision rules: token ids and flags, no word lists.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotRulesConfig {
    /// Maximum live versions per directed slot, including the current one (declared and positive).
    pub max_versions: u32,
    /// How a mention's referent is constructed (declared).
    pub identity: IdentityPolicy,
    /// A span's subject may be the first token after its last label (a topic).
    pub topic: bool,
    /// Tokens that stand for the most recent subject.
    pub pronouns: Vec<u32>,
    /// The token that follows a label ("label :"); the label token itself is never a key.
    pub label: Option<u32>,
    /// The token that marks a span as a question (it writes nothing and sets the condition).
    pub question: Option<u32>,
}

/// One stage below the open vocabulary, in stack order.
#[derive(Clone, Debug, PartialEq)]
pub enum StageConfig {
    Exact(ExactMixConfig),
    Evidence(MaskEvidenceConfig),
    Slots(SlotStageConfig),
}

impl StageConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            StageConfig::Exact(_) => "exact_log_linear",
            StageConfig::Evidence(_) => "mask_evidence",
            StageConfig::Slots(_) => "slots",
        }
    }
}

/// The open vocabulary on top of the stack: the alphabet and the spelling read's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SpellStageConfig {
    pub symbols: Vec<char>,
    pub fallback: usize,
    pub params: SpellParams,
    /// The most spelled words a document may remember (`None`: bounded by the session's ids only).
    pub max_words: Option<usize>,
}

/// One stage above the open vocabulary, in stack order.
#[derive(Clone, Debug, PartialEq)]
pub enum TopStageConfig {
    Numeric(NumericReadConfig),
}

impl TopStageConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            TopStageConfig::Numeric(_) => "numeric_read",
        }
    }
}

/// Refusals of the unknown token's declaration: it is named exactly when the open vocabulary is.
pub const UNK_WITHOUT_SPELL: &str =
    "an unknown token without an open vocabulary (spell): nothing spells it";
pub const UNK_WITHOUT_SPELL_MISSING: &str = "an open vocabulary (spell) without its unknown token";

/// The whole composition: base model → stages (in order) → open vocabulary (optional) → stages
/// above it (in order).
#[derive(Clone, Debug, PartialEq)]
pub struct ComposeConfig {
    /// The segment end token of the base vocabulary (END).
    pub end: u32,
    /// The base vocabulary's unknown token, which the open vocabulary spells: given exactly when `spell` is (a
    /// composition without an open vocabulary has no unknown token to name).
    pub unk: Option<u32>,
    pub stages: Vec<StageConfig>,
    pub spell: Option<SpellStageConfig>,
    /// Stages above the open vocabulary (they need it).
    pub top: Vec<TopStageConfig>,
}

impl ComposeConfig {
    /// Validity of the settings on their own (the data are checked against them by
    /// [`super::Composition::new`]).
    pub fn check(&self) -> Result<(), String> {
        match (self.unk, &self.spell) {
            (Some(u), Some(_)) if u == self.end => {
                return Err("the end and unknown tokens must differ".into())
            }
            (None, Some(_)) => return Err(UNK_WITHOUT_SPELL_MISSING.into()),
            (Some(_), None) => return Err(UNK_WITHOUT_SPELL.into()),
            _ => {}
        }
        if !self.top.is_empty() && self.spell.is_none() {
            return Err("stages above the open vocabulary need it".into());
        }
        for t in &self.top {
            match t {
                TopStageConfig::Numeric(c) => c.check()?,
            }
        }
        let mut kinds: Vec<&str> = self.stages.iter().map(|s| s.kind()).collect();
        kinds.extend(self.top.iter().map(|t| t.kind()));
        kinds.sort_unstable();
        if kinds.windows(2).any(|w| w[0] == w[1]) {
            return Err("at most one stage of each kind".into());
        }
        for s in &self.stages {
            match s {
                StageConfig::Exact(c) => {
                    if !(c.k_base.is_finite() && c.w.is_finite()) {
                        return Err("exact_log_linear: weights must be finite".into());
                    }
                    if !(c.floor > 0.0 && c.floor.is_finite()) {
                        return Err("exact_log_linear: floor must be finite and > 0".into());
                    }
                }
                StageConfig::Evidence(c) => {
                    if !(c.g_new.is_finite() && c.g_old.is_finite()) {
                        return Err("mask_evidence: coefficients must be finite".into());
                    }
                }
                StageConfig::Slots(c) => {
                    if c.rules.label.is_some() && c.rules.label == c.rules.question {
                        return Err("slots: the label and question tokens must differ".into());
                    }
                }
            }
        }
        Ok(())
    }
}
