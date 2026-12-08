//! `config.capabilities` (version 1, feature `capabilities/1`): the model's capability library, in the
//! canonical store form of `qlm_program::capability::json` (one implementation):
//!
//! ```text
//! {"version": 1,
//!  "capabilities": {ID: {"frame": {"data": n, "constants": [c, ...]}, "nodes": [NODE, ...],
//!                        "dependencies": [ID, ...], "interface": INTERFACE}, ...}}
//! ```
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
use serde_json::{json, Value};

pub(super) const NAME: &str = "capabilities";

pub(super) fn to_section(l: &ModelLibrary) -> Result<Value> {
    let c =
        capabilities_json(l.library()).map_err(|e| Error::Format(format!("config.{NAME}: {e}")))?;
    Ok(json!({"version": 1, "capabilities": c}))
}

pub(super) fn from_section(v: &Value) -> Result<ModelLibrary> {
    let s = Sec::versioned(&format!("config.{NAME}"), v, &["version", "capabilities"])?;
    s.get("capabilities")?;
    let e = |e: String| Error::Format(format!("{}: {e}", s.name));
    let l = ModelLibrary::new(capabilities(v).map_err(e)?).map_err(e)?;
    if l.is_empty() {
        return bad(format!("{}: an empty library", s.name));
    }
    Ok(l)
}
