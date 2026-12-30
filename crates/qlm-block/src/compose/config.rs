//! The composition's configuration: which stages, in which order, with which coefficients and rule settings. It is made
//! from the sections of a saved model ([`super::Composition::from_sections`]) or by a fit.
//!
//! The configuration holds no tables and no masks: those are data ([`super::ComposeData`]).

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

/// One stage, in stack order.
#[derive(Clone, Debug, PartialEq)]
pub enum StageConfig {
    Exact(ExactMixConfig),
    Evidence(MaskEvidenceConfig),
}

impl StageConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            StageConfig::Exact(_) => "exact_log_linear",
            StageConfig::Evidence(_) => "mask_evidence",
        }
    }
}

/// The whole composition: base model → stages (in order).
#[derive(Clone, Debug, PartialEq)]
pub struct ComposeConfig {
    /// The segment end token of the base vocabulary (END).
    pub end: u32,
    pub stages: Vec<StageConfig>,
}

impl ComposeConfig {
    /// Validity of the settings on their own (the data are checked against them by
    /// [`super::Composition::new`]).
    pub fn check(&self) -> Result<(), String> {
        let mut kinds: Vec<&str> = self.stages.iter().map(|s| s.kind()).collect();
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
            }
        }
        Ok(())
    }
}
