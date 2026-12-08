//! A request's library entry. Programs, operations and capabilities as JSON are the canonical forms of
//! `qlm_program::capability::json` (one implementation; [`crate::json`] re-exports them).

use crate::library::Entry;
use serde_json::Value;

/// A library entry (an ENTRY of `qlm_program::capability::json`, without or with an interface).
pub(super) fn entry(v: &Value) -> Result<Entry, String> {
    let (graph, frame) = qlm_program::capability::json::program(v)?;
    Ok(Entry { graph, frame })
}
