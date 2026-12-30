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
}

pub(super) const STAGES: [CompositionStage; 5] = [
    CompositionStage::Occurrences,
    CompositionStage::Clauses,
    CompositionStage::Selected,
    CompositionStage::ExactMemory,
    CompositionStage::MaskTerms,
];

/// The stages the engine had and no longer has: the slot memory, the spelled vocabulary and the numeric read.
pub const RETIRED: [&str; 3] = ["slots", "spell", "numeric_read"];
/// The archive tag whose engine runs a model that lists a retired stage.
pub const RETIRED_IN: &str = "archive/model/nr7-reference";

impl CompositionStage {
    pub fn name(&self) -> &'static str {
        match self {
            CompositionStage::Occurrences => crate::occurrence::NAME,
            CompositionStage::Clauses => crate::clause_read::NAME,
            CompositionStage::Selected => crate::selected_read::NAME,
            CompositionStage::ExactMemory => names::EXACT_MEMORY,
            CompositionStage::MaskTerms => names::MASK_TERMS,
        }
    }
    /// The stage of a name. A stage the engine had and no longer has is refused as retired, never passed over: a model
    /// that lists one answers with it, and would answer otherwise without it.
    pub fn parse(s: &str) -> Result<CompositionStage> {
        if RETIRED.contains(&s) {
            return Err(format!(
                "the engine no longer runs the stage {s:?}: a model that has it runs from the archive {RETIRED_IN}"
            ));
        }
        (STAGES.into_iter().find(|x| x.name() == s))
            .ok_or_else(|| format!("the engine has no stage {s:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retired_stage_is_refused_by_name_with_its_archive() {
        for name in RETIRED {
            let refused = CompositionStage::parse(name).unwrap_err();
            assert!(refused.contains("no longer runs"), "{refused}");
            assert!(refused.contains(name) && refused.contains(RETIRED_IN), "{refused}");
            assert!(STAGES.iter().all(|s| s.name() != name), "{name}");
        }
        assert!(CompositionStage::parse("unheard").unwrap_err().contains("has no stage"));
    }
}
