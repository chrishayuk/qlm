//! Importing an exported capability library into the canonical, content-addressed store
//! ([`qlm_program::capability::Library`]).
//!
//! An export is the JSON a curriculum run's promotion writes (for example MID-CURRICULUM-001's):
//! `{"capabilities": {name: {"operation": entry, "types": [...], "called": [names], ...}}, "source": …,
//! "source_sha256": …, "engine": …}`, where each `entry` is a promoted operation as
//! [`crate::json::operation_from_json`] reads it. Import changes nothing about a program: each operation is
//! inserted as it is, and the library stores its canonical form under its content identity (two names
//! with the same program share one id). Names, types and the export's provenance are kept beside the
//! library; they are for people and for typing calls, never part of an identity.

use crate::json::operation_from_json;
use qlm_program::capability::{Id, Library};
use serde_json::Value;

/// One imported capability: its name in the export, its identity in the library, and its
/// declared types (arguments first, the result last), as the export states them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedCapability {
    pub name: String,
    pub id: Id,
    pub types: Vec<String>,
    /// Whether the operation reads memory (then it needs a memory view to run).
    pub reads_memory: bool,
    /// Names of the capabilities it calls, as the export states them.
    pub calls: Vec<String>,
}

/// The export's own provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportSource {
    pub source: String,
    pub source_sha256: String,
    pub engine: String,
}

/// Imports every capability of an export (in name order) into a new library.
pub fn library_from_export(
    v: &Value,
) -> Result<(Library, Vec<ImportedCapability>, ExportSource), String> {
    let caps = v
        .get("capabilities")
        .and_then(Value::as_object)
        .ok_or("an export has a capabilities object")?;
    let text = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let source = ExportSource {
        source: text("source"),
        source_sha256: text("source_sha256"),
        engine: text("engine"),
    };
    let mut names: Vec<&String> = caps.keys().collect();
    names.sort();
    let mut lib = Library::new();
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let c = &caps[name];
        let entry = c
            .get("operation")
            .ok_or_else(|| format!("{name}: no operation"))?;
        let op = operation_from_json(entry).map_err(|e| format!("{name}: {e}"))?;
        let id = lib.insert(&op).map_err(|e| format!("{name}: {e:?}"))?;
        let strs = |k: &str| -> Vec<String> {
            c.get(k)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default()
        };
        let reads_memory = entry
            .pointer("/interface/memory")
            .and_then(Value::as_str)
            .is_some_and(|m| m != "none");
        out.push(ImportedCapability {
            name: name.clone(),
            id,
            types: strs("types"),
            reads_memory,
            calls: strs("called"),
        });
    }
    lib.validate().map_err(|e| format!("{e:?}"))?;
    Ok((lib, out, source))
}
