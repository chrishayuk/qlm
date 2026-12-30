//! Distribution steps and their places in the composition's order ([`crate::cycle::DistributionSteps`],
//! [`crate::compose::PlacedStep`]). The order is model data: each step names the stage it follows and the dense types it
//! reads and writes. Steps after the same stage form a chain by those types. A step may also read earlier distributions
//! of its position.
use super::CompositionStage;
use crate::evidence_read::EvidenceParams;

/// Where a step stands in the order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepPlace {
    /// Directly above the base model.
    Base,
    /// After this stage.
    Stage(CompositionStage),
    /// After every stage, those above the open vocabulary included.
    End,
}

/// A step's operator and its model data.
#[derive(Clone, Debug, PartialEq)]
pub enum StepRead {
    /// Shared ([`std::sync::Arc`]): the composition's step operators hold the same parameters.
    Evidence(std::sync::Arc<EvidenceParams>),
    Copy(std::sync::Arc<crate::copy_read::CopyParams>),
}

/// One step of the section.
#[derive(Clone, Debug, PartialEq)]
pub struct StepSection {
    pub name: String,
    pub after: StepPlace,
    /// Earlier distributions of the position it also reads: (after which place, under which dense type).
    pub reads: Vec<(StepPlace, String)>,
    pub from: String,
    pub to: String,
    pub read: StepRead,
}

/// A position name has one producer, even when several operators
/// consume it.
pub(crate) fn bindings<'a, T: PartialEq + 'a>(
    steps: impl Iterator<Item = (&'a str, &'a str, &'a [(T, String)])> + Clone,
    same_input: impl Fn(usize, &T, &str) -> bool,
) -> std::result::Result<std::collections::BTreeMap<&'a str, &'a T>, String> {
    let mut aliases = std::collections::BTreeMap::new();
    for (_, _, reads) in steps.clone() {
        let mut local = std::collections::BTreeSet::new();
        for (source, alias) in reads {
            if alias.is_empty()
                || alias.starts_with(crate::token_graph::BLOCK_PREFIX)
                || !local.insert(alias)
                || aliases
                    .insert(alias.as_str(), source)
                    .is_some_and(|old| old != source)
            {
                return Err(format!("invalid or ambiguous distribution input {alias:?}"));
            }
        }
    }
    // A retained row can name an immediate input of an earlier unit
    // only when both names identify that very producer. Never allow a
    // second output under this name, or a shadow in the consuming unit.
    for (i, (from, to, _)) in steps.enumerate() {
        if aliases.contains_key(to) {
            return Err(format!("retained input shadows chain row {to:?}"));
        }
        if aliases
            .get(from)
            .is_some_and(|source| !same_input(i, source, from))
        {
            return Err(format!("retained input shadows chain row {from:?}"));
        }
    }
    Ok(aliases)
}

/// Match each consumer to its own declarations. Aliases from another
/// step that happens to share its position do not satisfy its inputs.
pub(crate) fn check_inputs<'a, T>(
    name: &str,
    reads: &[(T, String)],
    required: impl Iterator<Item = &'a str>,
) -> std::result::Result<(), String> {
    let mut needed: std::collections::BTreeSet<_> = required.collect();
    for (_, alias) in reads {
        if !needed.remove(alias.as_str()) {
            return Err(format!("step {name:?}: unused distribution {alias:?}"));
        }
    }
    if let Some(input) = needed.first() {
        return Err(format!("step {name:?}: no declared source for {input:?}"));
    }
    Ok(())
}

impl crate::copy_read::CopyParams {
    pub(crate) fn position_inputs(&self) -> impl Iterator<Item = &str> {
        // The evidence must always be a distribution, never a block feature.
        std::iter::once(self.state_row.as_str())
            .filter(|r| !r.starts_with(crate::token_graph::BLOCK_PREFIX))
            .chain(std::iter::once(self.evidence_row.as_str()))
    }
}

impl EvidenceParams {
    pub(crate) fn position_inputs(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.state.leading.as_str())
            .chain(self.state.groups.iter().map(|g| g.row.as_str()))
            .filter(|r| !r.starts_with(crate::token_graph::BLOCK_PREFIX))
    }
}
