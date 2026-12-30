//! The stages above the base model, innermost first.
use super::{names, Result};

/// A stage of the composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionStage {
    Occurrences,
    /// The clause read, over the row of every stage below it.
    Clauses,
    /// The selected read, directly above the clause read, whose edges it reads.
    Selected,
    /// The exact memory, composed by the mixture section's `exact`.
    ExactMemory,
    /// The mixture section's mask terms, in order.
    MaskTerms,
    Slots,
    Spell,
    /// The computation reads above the open vocabulary (the numeric_read section).
    NumericRead,
}

pub(super) const STAGES: [CompositionStage; 8] = [
    CompositionStage::Occurrences,
    CompositionStage::Clauses,
    CompositionStage::Selected,
    CompositionStage::ExactMemory,
    CompositionStage::MaskTerms,
    CompositionStage::Slots,
    CompositionStage::Spell,
    CompositionStage::NumericRead,
];

impl CompositionStage {
    pub fn name(&self) -> &'static str {
        match self {
            CompositionStage::Occurrences => crate::occurrence::NAME,
            CompositionStage::Clauses => crate::clause_read::NAME,
            CompositionStage::Selected => crate::selected_read::NAME,
            CompositionStage::ExactMemory => names::EXACT_MEMORY,
            CompositionStage::MaskTerms => names::MASK_TERMS,
            CompositionStage::Slots => names::SLOTS,
            CompositionStage::Spell => names::SPELL,
            CompositionStage::NumericRead => names::NUMERIC_READ,
        }
    }
    /// The stage of a name.
    pub fn parse(s: &str) -> Result<CompositionStage> {
        (STAGES.into_iter().find(|x| x.name() == s))
            .ok_or_else(|| format!("the engine has no stage {s:?}"))
    }
}
