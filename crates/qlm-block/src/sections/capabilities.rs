//! `config.capabilities` (version 1, feature `capabilities/1`): the model's capability library, in the
//! canonical store form of `qlm_program::capability::json` (one implementation):
//!
//! ```text
//! {"version": 1,
//!  "capabilities": {ID: {"frame": {"data": n, "constants": [c, ...]}, "nodes": [NODE, ...],
//!                        "dependencies": [ID, ...], "interface": INTERFACE}, ...},
//!  "provenance": {ID: PROVENANCE, ...}}            (optional)
//! ```
//!
//! `provenance` (optional; omitted when no record exists, refused when empty) holds the promotion provenance of
//! promoted capabilities, by content id: `{"mode", "composed_from": [ID, ...], "template": ID, "constants": ID,
//! "verification": {"kind", "cases", "domain", "case_set", "work"}}` (`qlm_synth::compose::json::provenance_json`).
//! It sits OUTSIDE the `capabilities` map, so no capability's content id changes; being in the manifest, it is
//! covered by the checkpoint id. Each record is checked on load ([`crate::model_library::check_provenance`]): its
//! capability is in the library and the ids it was composed from are that capability's dependencies. A checkpoint
//! without the field loads exactly as before.
//!
//! The library is part of the manifest, so the checkpoint id covers it. Loading checks it whole: every
//! entry's content id (the SHA-256 of its canonical form) is the id it is stored under, and every
//! dependency is present; a tampered or incomplete library is refused. An empty library is refused (it
//! would be a section that says nothing). The numeric read names capabilities by id
//! ([`crate::compose::NumericReadConfig`]); they resolve against this library.

use super::fields::{bad, Sec};
use crate::model_library::ModelLibrary;
use qlm_format::{Error, Result};
use qlm_program::capability::json::{capabilities, capabilities_json};
use qlm_program::capability::Id;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) const NAME: &str = "capabilities";

pub(super) fn to_section(l: &ModelLibrary) -> Result<Value> {
    let c =
        capabilities_json(l.library()).map_err(|e| Error::Format(format!("config.{NAME}: {e}")))?;
    let mut v = json!({"version": 1, "capabilities": c});
    if !l.provenances().is_empty() {
        let p: serde_json::Map<String, Value> = (l.provenances().iter())
            .map(|(id, r)| (id.to_string(), r.clone()))
            .collect();
        v["provenance"] = Value::Object(p);
    }
    Ok(v)
}

pub(super) fn from_section(v: &Value) -> Result<ModelLibrary> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &["version", "capabilities", "provenance"],
    )?;
    s.get("capabilities")?;
    let e = |e: String| Error::Format(format!("{}: {e}", s.name));
    let l = ModelLibrary::new(capabilities(v).map_err(e)?).map_err(e)?;
    if l.is_empty() {
        return bad(format!("{}: an empty library", s.name));
    }
    let Some(p) = v.get("provenance") else {
        return Ok(l);
    };
    let p = (p.as_object())
        .filter(|p| !p.is_empty())
        .ok_or_else(|| Error::Format(format!("{}.provenance: a non-empty object", s.name)))?;
    let records = (p.iter())
        .map(|(k, r)| {
            let id: Id = (k.parse()).map_err(|x| format!("provenance key {k:?}: {x:?}"))?;
            Ok((id, r.clone()))
        })
        .collect::<std::result::Result<BTreeMap<Id, Value>, String>>()
        .map_err(e)?;
    l.with_provenance(records).map_err(e)
}
