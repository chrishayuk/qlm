//! What each part of a saved model means to the engine that wrote it. The names are the engine's own, one for each
//! kind of section, and a new one says that the same numbers now mean something else. A part with another meaning
//! than this engine's is refused, so an old revision cannot run under new rules in silence.
use crate::saved::{
    revision::{text, Node},
    schema::name,
    Refusal, Result,
};
use crate::sections::{CompositionStage as Stage, COMPOSITION, FEATURES};

/// The engine has no name for the meaning of the base model yet.
pub const BASE: &str = "base/1";
pub const PROGRAMS: &[&str] = &["capabilities", "capability_address", "execution_contracts"];
pub const GRAPH_CALLS: &[&str] = &["graph_calls"];
pub const STEP: &[&str] = &["steps"];
/// What it means that stages follow one another.
pub const STAGES: &[&str] = &[COMPOSITION];

/// The sections that a stage's node holds.
pub fn of_stage(stage: Stage) -> &'static [&'static str] {
    match stage {
        Stage::ExactMemory => &["exact_memory", "mixture"],
        Stage::MaskTerms => &["mixture"],
        Stage::Slots => &["slots"],
        Stage::Spell => &["spell"],
        Stage::NumericRead => &["numeric_read", "read_policy", "read_templates"],
        Stage::Occurrences => &["occurrence_read"],
        Stage::Clauses => &["clause_read"],
        Stage::Selected => &["selected_read"],
    }
}
/// What this engine means by these sections.
pub fn now(sections: &[&str]) -> Result<String> {
    let one = |s: &&str| {
        let found = FEATURES.iter().find(|(name, _)| name == s);
        found
            .map(|(_, meaning)| *meaning)
            .ok_or_else(|| format!("the engine has no {s}"))
    };
    Ok(sections
        .iter()
        .map(one)
        .collect::<Result<Vec<_>, _>>()?
        .join(" "))
}
pub fn check(node: &Node<'_, '_>, now: &str) -> Result<()> {
    check_as(node, name::MEANING, now)
}
/// The same for a meaning that `property` holds.
pub fn check_as(node: &Node<'_, '_>, property: &'static str, now: &str) -> Result<()> {
    let saved = node.get(property).and_then(text);
    if saved == Some(now) {
        return Ok(());
    }
    Err(Refusal::Meaning {
        part: node.label().into(),
        saved: saved.unwrap_or("nothing").into(),
        engine: now.into(),
    })
}
