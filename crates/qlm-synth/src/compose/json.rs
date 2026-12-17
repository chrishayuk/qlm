//! The JSON form of a promotion ([`super::from_template`]), through [`crate::json::run_request`]:
//!
//! ```json
//! {"promote": {"template": [STEP, ...], "constants": [1, 2], "capabilities": {ID: CAPABILITY, ...},
//!              "cases": [{"inputs": [3], "output": 6}, ...], "domain": "the caller's statement",
//!              "work": n, "store_bits": n, "result_bits": n, "work_bits": n, "max_steps": n}}
//! ```
//! `template` is the template's JSON form (`qlm_program::template`; what `run_cycle` returns); `capabilities` the
//! library holding the step capabilities (the `capabilities` form of [`crate::json`]); `cases` the caller's
//! verification cases (integers); `work` and `store_bits` bound each call, `result_bits` and `work_bits` the ALU,
//! `max_steps` the meter every case draws on. Every field is required and an unknown one refused; limits are
//! positive.
//!
//! Result: `{"id", "new", "operation": ENTRY (with its interface), "capabilities": the library after admission,
//! "provenance": {"mode": "acquired", "composed_from": [ID, ...], "template": ID, "constants": ID (the hash of the
//! constant values; the template id is relative to them), "verification": {"kind":
//! "functional test (caller cases)", "cases", "domain", "case_set", "work"}}, "steps": the meter's steps used}`. A
//! refusal is an error naming its reason.

use super::{from_template, CallBounds, Case, Provenance, VerifyPlan};
use crate::budget::Meter;
use crate::json::{capabilities, capabilities_json, field, limit, only, operation_json};
use qlm_alu::{Alu, Limits, Value as Num};
use qlm_program::template::Template;
use serde_json::{json, Value};

fn int(v: &Value, what: &str) -> Result<Num, String> {
    (v.as_i64())
        .map(Num::int)
        .ok_or_else(|| format!("`{what}` holds a non-integer"))
}

fn ints(v: &Value, what: &str) -> Result<Vec<Num>, String> {
    (v.as_array()
        .ok_or_else(|| format!("`{what}` must be an array"))?)
    .iter()
    .map(|x| int(x, what))
    .collect()
}

/// The verification cases of a request (`[{"inputs": [...], "output": v}, ...]`).
pub fn cases_from_json(v: &Value) -> Result<Vec<Case>, String> {
    (v.as_array().ok_or("`cases` must be an array")?)
        .iter()
        .map(|c| {
            only(c, "case", &["inputs", "output"])?;
            Ok(Case {
                inputs: ints(field(c, "inputs")?, "inputs")?,
                output: int(field(c, "output")?, "output")?,
            })
        })
        .collect()
}

/// A provenance record as JSON.
pub fn provenance_json(p: &Provenance) -> Value {
    json!({
        "mode": p.mode.name(),
        "composed_from": p.composed_from.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "template": p.template.to_string(),
        "constants": p.constants.to_string(),
        "verification": verification_json(&p.verification),
    })
}

pub(super) fn verification_json(v: &super::VerificationRecord) -> Value {
    json!({
            "kind": v.kind.label(),
            "cases": v.cases,
            "domain": v.domain,
            "case_set": v.case_set.to_string(),
            "work": v.work,
    })
}

/// Runs a promotion request (see the module documentation).
pub fn run(v: &Value) -> Result<Value, String> {
    only(v, "request", &["promote"])?;
    let p = field(v, "promote")?;
    let known = [
        "template",
        "constants",
        "capabilities",
        "cases",
        "domain",
        "work",
        "store_bits",
        "result_bits",
        "work_bits",
        "max_steps",
    ];
    only(p, "promote", &known)?;
    if let Some(k) = known.iter().find(|k| p.get(**k).is_none()) {
        return Err(format!("promote: missing field `{k}`"));
    }
    let template = Template::from_json(&p["template"])?;
    let constants = ints(&p["constants"], "constants")?;
    let mut library = capabilities(&json!({"capabilities": p["capabilities"]}))?;
    let plan = VerifyPlan {
        cases: cases_from_json(&p["cases"])?,
        domain: (p["domain"].as_str())
            .ok_or("`domain` must be text")?
            .to_string(),
    };
    let alu = Alu::new(Limits::bounded(
        limit(p, "result_bits")?,
        limit(p, "work_bits")?,
    ));
    let bounds = CallBounds {
        work: limit(p, "work")?,
        store_bits: limit(p, "store_bits")?,
    };
    let mut meter = Meter::new(u64::MAX, limit(p, "max_steps")?);
    let out = from_template(
        &template,
        &constants,
        &mut library,
        &plan,
        &alu,
        bounds,
        &mut meter,
    )
    .map_err(|r| r.to_string())?;
    Ok(json!({
        "id": out.id.to_string(),
        "new": out.new,
        "operation": operation_json(&out.operation)?,
        "capabilities": capabilities_json(&library)?,
        "provenance": provenance_json(&out.provenance),
        "steps": meter.work.used,
    }))
}
