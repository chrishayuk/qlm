//! `config.capability_address` (version 1, feature `capability-address/1`): a fitted capability address
//! ([`crate::capability_address::CapabilityAddress`], the counted table P(capability | features)) in its JSON form:
//!
//! ```text
//! {"version": 1, "address": {"version": 1, "semantics", "families": [...], "smoothing": "<decimal>",
//!                            "capabilities": {ID: n}, "counts": {feature: {ID: n}}, "id": CONTENT_ID}}
//! ```
//!
//! `address` is exactly [`crate::capability_address::CapabilityAddress::to_json`]: the content id is required and
//! verified on load, so a tampered table is refused. The table scores the model's Capability nodes, which resolve
//! through the capability library, so the section needs the `capabilities` section and every capability the table
//! names must be in it ([`super::Sections::check`]). The table holds no float (its smoothing is a decimal string).

use super::fields::Sec;
use crate::capability_address::CapabilityAddress;
use qlm_format::{Error, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "capability_address";

pub(super) fn to_section(a: &CapabilityAddress) -> Value {
    json!({"version": 1, "address": a.to_json()})
}

pub(super) fn from_section(v: &Value) -> Result<CapabilityAddress> {
    let s = Sec::versioned(&format!("config.{NAME}"), v, &["version", "address"])?;
    CapabilityAddress::from_json(s.get("address")?)
        .map_err(|e| Error::Format(format!("{}.address: {e}", s.name)))
}
