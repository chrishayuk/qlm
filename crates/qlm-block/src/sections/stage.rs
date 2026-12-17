//! The stages of a composition and their names (`config.composition`).

use qlm_format::{Error, Result};

/// A stage of the composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionStage {
    /// The exact memory, composed by the mixture section's `exact`.
    ExactMemory,
    /// The mixture section's mask terms, in order.
    MaskTerms,
    Slots,
    Spell,
    /// The computation reads above the open vocabulary (the numeric_read section).
    NumericRead,
}

pub(super) const STAGES: [CompositionStage; 5] = [
    CompositionStage::ExactMemory,
    CompositionStage::MaskTerms,
    CompositionStage::Slots,
    CompositionStage::Spell,
    CompositionStage::NumericRead,
];

impl CompositionStage {
    pub fn name(&self) -> &'static str {
        match self {
            CompositionStage::ExactMemory => "exact_memory",
            CompositionStage::MaskTerms => "mask_terms",
            CompositionStage::Slots => "slots",
            CompositionStage::Spell => "spell",
            CompositionStage::NumericRead => "numeric_read",
        }
    }
    /// The stage of a name.
    pub fn parse(s: &str) -> Result<CompositionStage> {
        STAGES
            .into_iter()
            .find(|x| x.name() == s)
            .ok_or(Error::Format(format!(
                "config.composition: unknown stage {s:?}"
            )))
    }
}
