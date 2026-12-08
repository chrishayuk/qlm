//! Effect acquisition as a JSON request, a stage of [`crate::json::run_request`] (dispatched on the
//! `effect` field):
//!
//! ```json
//! {"effect": {"ops": ["ADD", "SUB"], "max_size": 2, "max_terms": 1000, "max_orientations": 2,
//!             "steps": {"base": 16, "per_unit": 0, "max": 16}, "store_bits": 65536,
//!             "result_bits": 256, "work_bits": 512},
//!  "budget": {"max_expansions": n, "max_steps": n},
//!  "examples": [{"n": 3 | null, "before": [STATE, ...], "after": [STATE, ...]}
//!             | {"n": 3 | null, "before": [STATE, ...], "answer": 7}, ...],
//!  "time_limit_secs": 60}
//! ```
//!
//! A STATE is a count, `null` (unknown) or `"absent"`; `before` lists the example's participants in
//! order of mention, `after` the same participants. Every field is required except `time_limit_secs`,
//! an unknown field is refused, and limits are positive.
//!
//! Result: `{"found", "status", "kind": "update" | "query", "arity", "effect"` (the effect's JSON,
//! `qlm_program::effect::json`, or `null`), `"capabilities"` (its programs, by id),
//! `"hypotheses"` (per role `"keep"`, `"unknown"` or a TERM; a query's one TERM), `"orientations"` (per
//! example, the participants bound to roles 0, 1, ..., or `null`), `"fitted", "candidates", "tested",
//! "expansions", "steps", "secs"}`. A TERM is `"n"`, `"r<i>"` (role `i`) or `[OP, TERM, TERM]`.

use super::order::Hypothesis;
use super::{
    acquire, EffectAcquisition, EffectPlan, EffectStatus, Kind, Observation, RoleState, Transition,
};
use crate::budget::{Meter, Spent};
use crate::json::{field, limit, only, uint};
use crate::task::check_limits;
use qlm_alu::{AluOp, BigInt, Limits};
use qlm_program::capability::Library;
use qlm_program::effect::json::effect_json;
use qlm_program::effect::Term;
use qlm_program::graph::StepBound;
use serde_json::{json, Value};
use std::sync::atomic::AtomicBool;

/// A parsed effect request.
pub struct EffectRequest {
    pub plan: EffectPlan,
    pub meter: Meter,
    pub examples: Vec<Transition>,
}

/// Parses an effect request (the fields other than `time_limit_secs`, which the caller reads).
pub fn parse_effect_request(v: &Value) -> Result<EffectRequest, String> {
    only(
        v,
        "request",
        &["effect", "budget", "examples", "time_limit_secs"],
    )?;
    let p = field(v, "effect")?;
    only(
        p,
        "effect",
        &[
            "ops",
            "max_size",
            "max_terms",
            "max_orientations",
            "steps",
            "store_bits",
            "result_bits",
            "work_bits",
        ],
    )?;
    let ops = (field(p, "ops")?.as_array())
        .ok_or("`ops` must be an array")?
        .iter()
        .map(|o| {
            o.as_str()
                .and_then(|s| s.parse::<AluOp>().ok())
                .ok_or(format!("unknown operation {o}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let steps = field(p, "steps")?;
    only(steps, "steps", &["base", "per_unit", "max"])?;
    let limits = Limits::bounded(limit(p, "result_bits")?, limit(p, "work_bits")?);
    check_limits(limits).map_err(|e| format!("`result_bits`, `work_bits`: {e:?}"))?;
    let plan = EffectPlan {
        ops,
        max_size: uint(p, "max_size")? as usize,
        max_terms: limit(p, "max_terms")? as usize,
        max_orientations: limit(p, "max_orientations")? as usize,
        steps: StepBound {
            base: uint(steps, "base")?,
            per_unit: uint(steps, "per_unit")?,
            max: limit(steps, "max")?,
        },
        store_bits: limit(p, "store_bits")?,
        limits,
    };
    let b = field(v, "budget")?;
    only(b, "budget", &["max_expansions", "max_steps"])?;
    let meter = Meter::new(limit(b, "max_expansions")?, limit(b, "max_steps")?);
    let examples = (field(v, "examples")?.as_array())
        .ok_or("`examples` must be an array")?
        .iter()
        .map(transition)
        .collect::<Result<_, _>>()?;
    Ok(EffectRequest {
        plan,
        meter,
        examples,
    })
}

fn transition(v: &Value) -> Result<Transition, String> {
    only(v, "example", &["n", "before", "after", "answer"])?;
    let n = match field(v, "n")? {
        Value::Null => None,
        x => Some(BigInt::from(
            x.as_i64().ok_or("`n` must be an integer or null")?,
        )),
    };
    let states = |key: &str| -> Result<Vec<RoleState>, String> {
        (field(v, key)?.as_array())
            .ok_or(format!("`{key}` must be an array"))?
            .iter()
            .map(|s| match s {
                Value::Null => Ok(RoleState::Unknown),
                Value::String(a) if a == "absent" => Ok(RoleState::Absent),
                x => (x.as_i64().map(|c| RoleState::Value(BigInt::from(c))))
                    .ok_or(format!("a state is a count, null or \"absent\", not {x}")),
            })
            .collect()
    };
    let observation = match (v.get("after"), v.get("answer")) {
        (Some(_), None) => Observation::After(states("after")?),
        (None, Some(a)) => Observation::Answer(BigInt::from(
            a.as_i64().ok_or("`answer` must be an integer")?,
        )),
        _ => return Err("an example has `after` or `answer`".into()),
    };
    Ok(Transition {
        n,
        before: states("before")?,
        observation,
    })
}

/// Runs a parsed request.
pub fn run(
    req: &mut EffectRequest,
    cancel: Option<&AtomicBool>,
) -> Result<EffectAcquisition, String> {
    acquire(&req.examples, &req.plan, &mut req.meter, cancel).map_err(|e| format!("{e:?}"))
}

/// A term as JSON (see the module documentation).
pub fn term_json(t: &Term) -> Value {
    match t {
        Term::Number => json!("n"),
        Term::Role(i) => json!(format!("r{i}")),
        Term::Apply(op, a, b) => json!([op.name(), term_json(a), term_json(b)]),
    }
}

/// The term `v` describes (the form [`term_json`] writes): `"n"`, `"r<i>"` or `[OP, TERM, TERM]` with a
/// binary ALU operation; nested at most `max_depth` levels.
pub fn term_from_json(v: &Value, max_depth: usize) -> Result<Term, String> {
    match v {
        Value::String(s) if s == "n" => Ok(Term::Number),
        Value::String(s) => (s.strip_prefix('r'))
            .filter(|i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|i| i.parse().ok())
            .map(Term::Role)
            .ok_or(format!("a term leaf is \"n\" or \"r<i>\", not {s:?}")),
        Value::Array(a) if a.len() == 3 => {
            if max_depth == 0 {
                return Err("a term nested too deeply".into());
            }
            let op = (a[0].as_str().and_then(|o| o.parse::<AluOp>().ok()))
                .filter(|o| o.arity() == 2)
                .ok_or(format!("not a binary operation: {}", a[0]))?;
            Ok(Term::Apply(
                op,
                Box::new(term_from_json(&a[1], max_depth - 1)?),
                Box::new(term_from_json(&a[2], max_depth - 1)?),
            ))
        }
        other => Err(format!(
            "a term is \"n\", \"r<i>\" or [OP, TERM, TERM], not {other}"
        )),
    }
}

fn hypothesis_json(h: &Hypothesis) -> Value {
    match h {
        Hypothesis::Keep => json!("keep"),
        Hypothesis::Unknown => json!("unknown"),
        Hypothesis::Set(t) => term_json(t),
    }
}

fn status(s: EffectStatus) -> &'static str {
    match s {
        EffectStatus::Found => "found",
        EffectStatus::Exhausted => "exhausted",
        EffectStatus::Spent(Spent::Expansions) => "out_of_budget: expansions",
        EffectStatus::Spent(Spent::Steps) => "out_of_budget: steps",
        EffectStatus::Cancelled => "cancelled",
        EffectStatus::Disagreed => "disagreed",
    }
}

/// The result as JSON (see the module documentation).
pub fn effect_result_json(
    a: &EffectAcquisition,
    meter: &Meter,
    secs: f64,
) -> Result<Value, String> {
    let mut library = Library::new();
    let effect = (a.effect.as_ref())
        .map(|e| {
            e.insert_into(&mut library).map_err(|e| format!("{e:?}"))?;
            effect_json(e).map_err(|e| format!("{e:?}"))
        })
        .transpose()?;
    Ok(json!({
        "found": a.status == EffectStatus::Found,
        "status": status(a.status),
        "kind": match a.kind { Kind::Update => "update", Kind::Query => "query" },
        "arity": a.arity,
        "effect": effect,
        "capabilities": crate::json::capabilities_json(&library)?,
        "hypotheses": a.hypotheses.as_ref().map(|h| h.iter().map(hypothesis_json).collect::<Vec<_>>()),
        "orientations": a.orientations,
        "fitted": a.fitted,
        "candidates": a.candidates,
        "tested": a.tested,
        "expansions": meter.expansions,
        "steps": meter.work.used,
        "secs": secs,
    }))
}
