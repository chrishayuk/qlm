//! The exact memory and its mixture: the two stages every request ends with.
use super::super::native::{mixture, Limits};
use super::record::{decimals, outcome, recorded, section};
use super::request::{Memory, Mix, COMPOSITION};
use super::{Event, Observer, Refusal, Stage};
use crate::compose::ExactMixConfig;
use crate::mix::ExactMix;
use crate::sections::{exact, mixture as mixed, Mixture, Sections};
use crate::{ExactConfig, ExactMemory, Model};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

impl Memory {
    pub(super) fn config(&self) -> ExactConfig {
        ExactConfig {
            order: self.order,
            discount: self.discount,
            floor: self.floor,
        }
    }
}

/// What the finished stage reports of the tables.
pub(super) fn counted(memory: &ExactMemory, documents: usize) -> Value {
    let rows: Vec<usize> = memory.tables().iter().map(|t| t.len()).collect();
    json!({"documents": documents, "rows": rows})
}

/// The held-out documents of a mixture, and how its memory's history starts.
pub(super) struct Heldout<'a> {
    pub prefix: &'a [u32],
    pub train: &'a [Vec<Vec<u32>>],
    pub check: &'a [Vec<Vec<u32>>],
}

/// Fit the mixture's two weights over the frozen base and memory. Returns the mixture and what the fit measured.
pub(super) fn mix(
    base: &Model,
    memory: &Arc<ExactMemory>,
    settings: &Mix,
    held: &Heldout,
    observer: Observer,
) -> Result<(ExactMix, Value), Refusal> {
    let progress = |p| (observer.report)(Stage::Mixture, Event::Progress(p));
    let from = ExactMixConfig {
        k_base: settings.start[0],
        w: settings.start[1],
        floor: settings.floor,
        prefix: held.prefix.to_vec(),
    };
    let limits: Limits = settings.limits;
    let (weights, alone, check, check_alone, checked) = mixture(
        base,
        memory.clone(),
        from,
        held.train,
        held.check,
        limits,
        observer.cancel,
        &progress,
    )
    .map_err(Refusal::of(Stage::Mixture))?;
    let (k_base, w) = (weights.parameters[0], weights.parameters[1]);
    let mut measured = outcome(&weights);
    measured["k_base"] = json!(k_base);
    measured["w"] = json!(w);
    measured["base_alone"] = json!(alone);
    measured["check"] =
        json!({"objective": check, "base_alone": check_alone, "positions": checked});
    let mix = ExactMix::LogLinear {
        k_base,
        w,
        floor: settings.floor,
    };
    Ok((mix, measured))
}

/// The sections of a base composed with its exact memory.
pub(super) fn composed(memory: Arc<ExactMemory>, mix: ExactMix, prefix: Vec<u32>) -> Sections {
    Sections {
        exact: Some(memory),
        mixture: Some(Mixture {
            exact: Some(mix),
            mask_terms: vec![],
        }),
        composition: COMPOSITION.to_vec(),
        exact_prefix: prefix,
        ..Default::default()
    }
}

/// Provenance of the sections [`composed`] gives. `sources` are the counted text's, then the held-out text's.
pub(super) fn provenance(
    sources: [&Value; 2],
    memory: &Memory,
    counted: Value,
    settings: &Mix,
    measured: &Value,
) -> BTreeMap<String, Value> {
    let [text, heldout] = sources;
    BTreeMap::from([
        (
            exact::NAME.into(),
            section(
                text,
                json!({"settings": recorded(memory), "counted": counted}),
            ),
        ),
        (
            mixed::NAME.into(),
            section(
                heldout,
                json!({"settings": recorded(settings), "fit": decimals(measured.clone())}),
            ),
        ),
        (
            crate::sections::COMPOSITION.into(),
            section(text, Value::Null),
        ),
    ])
}
