//! `config.selected_read`: the policy of [`crate::selected_read::SelectedRead`]. It has no arrays.
use crate::selected_read::SelectedRead;
use qlm_format::{Checkpoint, Error, NativeRefusal, Result};
use serde_json::Value;

pub(crate) fn invalid() -> Error {
    Error::Native(NativeRefusal::Unadmitted(
        "config.selected_read: invalid policy",
    ))
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value) -> Result<SelectedRead> {
    let read = SelectedRead::header(v).ok_or_else(invalid)?;
    read.check(ck.vocab.len() + 1).map_err(|_| invalid())?;
    Ok(read)
}

pub(super) fn to_section(read: &SelectedRead, vocab: &[String]) -> Result<Value> {
    read.check(vocab.len() + 1).map_err(|_| invalid())?;
    serde_json::to_value(read).map_err(|e| Error::Format(e.to_string()))
}

/// Writes `parent` (a native checkpoint with the clause read) with `read` added as its last stage, and returns the
/// new checkpoint's id. `fit` is recorded as the read's provenance (its sources, settings and result). EXPERIMENT
/// (the composition run of 21 Dec 2026).
pub fn write_selected(
    parent: &qlm_format::Checkpoint,
    read: crate::selected_read::SelectedRead,
    fit: serde_json::Value,
    engine: String,
    out: &std::path::Path,
    created: &str,
) -> qlm_format::Result<String> {
    use qlm_format::native::{HASH_POPULATION, POLICIES};
    use serde_json::{json, Value};
    let sections = super::Sections::from_checkpoint(parent)?;
    if let Some(old) = &sections.selected {
        let mut upstream = read.clone();
        upstream.contribution = None;
        // a cache of the model, attached only where a predicate needs it
        upstream.slots.clone_from(&old.slots);
        if old != &upstream || read.contribution.is_none() {
            return super::fields::bad("contribution requires the unchanged redistribution parent");
        }
    }
    if sections.clauses.is_none() {
        return super::fields::bad("the selected read is written over a clause read, once");
    }
    let recorded = |keys: &[&str]| {
        let mut v = parent.manifest.get("provenance");
        for k in keys {
            v = v.and_then(|v| v.get(k));
        }
        v.cloned()
    };
    let (Some(Value::Object(old)), Some(population), Some(policies)) = (
        recorded(&["sections"]),
        recorded(&["hashes", HASH_POPULATION]),
        parent.config(POLICIES).cloned(),
    ) else {
        return super::fields::bad("it is not a native checkpoint");
    };
    let mut provenance: std::collections::BTreeMap<String, Value> = old.into_iter().collect();
    provenance.insert(
        crate::selected_read::NAME.into(),
        json!({"writer": concat!("qlm-block/sections/selected ", env!("CARGO_PKG_VERSION")),
            "sources": fit["sources"], "parent": parent.id, "experiment": true, "fit": fit}),
    );
    let mut joint = sections.clone();
    joint.selected = Some(read);
    if sections.selected.is_none() {
        joint.composition.push(super::CompositionStage::Selected);
    }
    let model = super::NativeModel::of_checkpoint(parent, &sections)?;
    let hashes = qlm_format::NativeHashes {
        engine,
        population: qlm_format::sha256_hex(
            json!([population, fit["sources"]]).to_string().as_bytes(),
        ),
    };
    super::write_native(
        &model,
        &joint,
        policies,
        &provenance,
        &[],
        &hashes,
        crate::sections::EntryPoint::SelectedTask,
        out,
        created,
    )
}
