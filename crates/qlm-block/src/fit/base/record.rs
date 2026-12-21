//! What a fit writes beside its arrays: the config, the policies and what provenance says of each stage.
use super::super::native::Estimate;
use super::Request;
use qlm_format::{native::POLICY_KEYS, Array};
use qlm_wgraph::linalg::Matrix;
use serde::Serialize;
use serde_json::{json, Map, Value};

/// The program that wrote a stage.
pub(super) const WRITER: &str = concat!("qlm-block/fit/base ", env!("CARGO_PKG_VERSION"));
/// Which rows the readout is fitted on.
pub(super) const READOUT_ROWS: &str = "the first sentences of the readout split, in file order";
/// Which documents the exact memory counts. It is wider than the readout's rows.
pub(super) const MEMORY_DOCUMENTS: &str =
    "every document of the statistics split and every document of the readout split, whole: the readout's \
     sentence limit does not apply";

/// Every policy group, undeclared. Format 3 admits only null (see the module documentation).
pub(super) fn policies() -> Value {
    Value::Object(
        POLICY_KEYS
            .iter()
            .map(|&k| (k.into(), Value::Null))
            .collect(),
    )
}

/// Reals as exact decimal strings: a hashed manifest holds no floats.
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

pub(super) fn table(m: &Matrix) -> Array {
    Array::new(vec![m.rows(), m.cols()], m.data().to_vec())
}

pub(in crate::fit) fn outcome(e: &Estimate) -> Value {
    json!({
        "converged": e.criterion.converged(), "criterion": e.criterion, "iterations": e.iterations,
        "objective": e.loss, "gradient_inf": e.gradient_inf, "positions": e.positions, "end_targets": e.ends,
    })
}

pub(super) fn config(request: &Request) -> Map<String, Value> {
    let Value::Object(config) = json!({
        "arm": request.model.arm, "d": request.embedding.dims, "dq": request.relevance.dq,
        "top": request.read.top, "soft": request.read.soft, "bands": request.relevance.bands,
        "use_att": true, "use_memory": false, "memory_semantics": null,
        "attention": request.read.attention,
    }) else {
        unreachable!("an object literal")
    };
    config
}

/// Provenance of one section.
pub(super) fn section(sources: &Value, rest: Value) -> Value {
    let mut p = json!({"writer": WRITER, "sources": sources});
    if let (Value::Object(p), Value::Object(rest)) = (&mut p, rest) {
        p.extend(rest);
    }
    p
}
