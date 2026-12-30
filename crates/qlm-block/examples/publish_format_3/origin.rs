//! What a checkpoint recorded about its origin, as the provenance of a revision. Nothing is invented: what a
//! checkpoint did not record says so.
use crate::Outcome;
use qlm_block::{
    saved::{
        self,
        provenance::{Record, BASE},
        Provenance,
    },
    Sections,
};
use qlm_format::Checkpoint;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

const NOT_RECORDED: &str = "not recorded";
/// Fields of the checkpoint's provenance that have a place of their own in a revision.
const PLACED: [&str; 7] = [
    "engine_revision",
    "entry_point",
    "hashes",
    "label",
    "model",
    "parents",
    "sections",
];

pub fn of(ck: &Checkpoint, sections: &Sections, stand_in: Option<String>) -> Outcome<Provenance> {
    let p = ck.provenance();
    let text = |k: &str| p[k].as_str().unwrap_or(NOT_RECORDED).to_string();
    let digest = |k: &str| -> Outcome<knotrail::Pin> {
        match p["hashes"][k].as_str() {
            Some(d) => Ok(saved::pin_of(d)?),
            // the checkpoint's own id stands for everything it was made from
            None => Ok(saved::pin_of(&ck.id)?),
        }
    };
    let mut records = BTreeMap::new();
    for part in saved::parts(sections) {
        // slot rules are part of the composition's record
        let entry = [part, "composition"]
            .iter()
            .find_map(|k| p["sections"].get(k));
        records.insert(
            part.to_string(),
            record(entry.ok_or_else(|| format!("no record of {part}"))?)?,
        );
    }
    let base = match &stand_in {
        Some(about) => {
            json!({"writer": "publish_format_3 stand-in", "sources": [], "about": about})
        }
        None => p["model"].clone(),
    };
    records.insert(BASE.into(), record(&base)?);
    let mut earlier = p["parents"].as_array().cloned().unwrap_or_default();
    let rest: Map<String, Value> = (p.as_object().into_iter().flatten())
        .filter(|(k, _)| !PLACED.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    earlier.push(
        json!({"checkpoint": ck.id, "format_version": ck.manifest["format_version"],
        "hashes": p["hashes"], "recorded": rest, "published_by": "publish_format_3",
        "engine_revision": qlm_format::ENGINE_REVISION}),
    );
    Ok(Provenance {
        engine_revision: text("engine_revision"),
        engine: digest("engine")?,
        entry_point: text("entry_point"),
        created: ck.manifest["created"]
            .as_str()
            .unwrap_or(NOT_RECORDED)
            .into(),
        population: digest("population")?,
        label: p["label"].as_str().map(String::from),
        records,
        earlier,
    })
}

/// A record whose sources are not all named by path and digest keeps them, as written, in its detail.
fn record(v: &Value) -> Outcome<Record> {
    if let Ok(r) = Record::of(v) {
        return Ok(r);
    }
    let mut v = v.clone();
    let o = v.as_object_mut().ok_or("a record is an object")?;
    let sources = o.insert("sources".into(), json!([])).unwrap_or(Value::Null);
    o.insert("sources_as_recorded".into(), sources);
    o.entry("writer").or_insert(NOT_RECORDED.into());
    Ok(Record::of(&v)?)
}
