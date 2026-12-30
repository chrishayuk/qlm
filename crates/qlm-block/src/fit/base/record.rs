//! What a fit records of each stage beside what the stage learned.
use super::super::native::Estimate;
use crate::saved::{self, provenance::Record};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The program that wrote a stage.
pub(super) const WRITER: &str = concat!("qlm-block/fit/base ", env!("CARGO_PKG_VERSION"));
/// Which rows the readout is fitted on.
pub(super) const READOUT_ROWS: &str = "the first sentences of the readout split, in file order";
/// Which documents the exact memory counts. It is wider than the readout's rows.
pub(super) const MEMORY_DOCUMENTS: &str =
    "every document of the statistics split and every document of the readout split, whole: the readout's \
     sentence limit does not apply";

/// Reals as exact decimal strings: a record holds no floats.
pub(in crate::fit) fn decimals(v: Value) -> Value {
    match v {
        Value::Number(n) if n.is_f64() => Value::String(n.to_string()),
        Value::Array(a) => a.into_iter().map(decimals).collect(),
        Value::Object(o) => o.into_iter().map(|(k, v)| (k, decimals(v))).collect(),
        other => other,
    }
}

pub(super) fn recorded(settings: impl Serialize) -> Value {
    decimals(serde_json::to_value(settings).expect("plain settings serialise"))
}

pub(in crate::fit) fn outcome(e: &Estimate) -> Value {
    json!({
        "converged": e.criterion.converged(), "criterion": e.criterion, "iterations": e.iterations,
        "objective": e.loss, "gradient_inf": e.gradient_inf, "positions": e.positions, "end_targets": e.ends,
    })
}

/// Provenance of one section.
pub(super) fn section(sources: &Value, rest: Value) -> Value {
    let mut p = json!({"writer": WRITER, "sources": sources});
    if let (Value::Object(p), Value::Object(rest)) = (&mut p, rest) {
        p.extend(rest);
    }
    p
}

/// The same records, checked for a writer and sources.
pub(super) fn records(parts: &BTreeMap<String, Value>) -> saved::Result<BTreeMap<String, Record>> {
    let of = |(part, r): (&String, &Value)| Ok((part.clone(), Record::of(r)?));
    parts.iter().map(of).collect()
}
