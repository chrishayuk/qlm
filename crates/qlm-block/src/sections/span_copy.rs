//! `config.span_copy` (version 1): the span copy channel's data and parameters.
//!
//! ```text
//! {"version": 1, "vocab": V1, "end": E, "hops": 2, "rho": "0.5", "recency": "0.0",
//!  "gate": {"kind": "off"}
//!        | {"kind": "sharpness", "single": "1.0", "later_reads": "renormalised" | "scaled"},
//!  "gamma": "2.0", "gamma_hi": null | "4.0", "exclude_prefix": true, "carry": false,
//!  "apply": "zero_sum" | "log_linear"}
//! span_copy_salience  <f8 [V1]
//! span_copy_query     |u1 [V1]
//! span_copy_skip      |u1 [V1]
//! ```

use super::fields::{bad, dec, floats, mask, Out, Sec};
use crate::span_copy::{Apply, FirstGate, LaterReads, SpanCopyConfig, SpanReadConfig};
use qlm_format::{Checkpoint, Error, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "span_copy";

pub(super) fn to_section(c: &SpanCopyConfig, out: &mut Out) -> Value {
    out.float(
        &format!("{NAME}_salience"),
        vec![c.salience.len()],
        c.salience.clone(),
    );
    out.mask(&format!("{NAME}_query"), &c.query);
    out.mask(&format!("{NAME}_skip"), &c.skip);
    let gate = match c.read.gate {
        FirstGate::Off => json!({"kind": "off"}),
        FirstGate::Sharpness { single, later } => {
            json!({"kind": "sharpness", "single": dec(single),
            "later_reads": match later { LaterReads::Renormalised => "renormalised", LaterReads::Scaled => "scaled" }})
        }
    };
    json!({"version": 1, "vocab": c.salience.len(), "end": c.end, "hops": c.read.hops,
           "rho": dec(c.read.rho), "recency": dec(c.read.recency), "gate": gate,
           "gamma": dec(c.gamma), "gamma_hi": c.gamma_hi.map(dec),
           "exclude_prefix": c.exclude_prefix, "carry": c.carry,
           "apply": match c.apply { Apply::ZeroSum => "zero_sum", Apply::LogLinear => "log_linear" }})
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value, v1: usize) -> Result<SpanCopyConfig> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &[
            "version",
            "vocab",
            "end",
            "hops",
            "rho",
            "recency",
            "gate",
            "gamma",
            "gamma_hi",
            "exclude_prefix",
            "carry",
            "apply",
        ],
    )?;
    let vocab = s.uint("vocab")? as usize;
    if vocab != v1 {
        return bad(format!(
            "{}.vocab {vocab}; the checkpoint has {v1} outcomes",
            s.name
        ));
    }
    let gv = s.get("gate")?;
    let gname = format!("{}.gate", s.name);
    let gate = match gv.get("kind").and_then(Value::as_str) {
        Some("off") => {
            Sec::new(&gname, gv, &["kind"])?;
            FirstGate::Off
        }
        Some("sharpness") => {
            let g = Sec::new(&gname, gv, &["kind", "single", "later_reads"])?;
            let later = match g.text("later_reads")? {
                "renormalised" => LaterReads::Renormalised,
                "scaled" => LaterReads::Scaled,
                x => {
                    return bad(format!(
                        "{gname}.later_reads {x:?}: \"renormalised\" or \"scaled\""
                    ))
                }
            };
            FirstGate::Sharpness {
                single: g.real("single")?,
                later,
            }
        }
        _ => return bad(format!("{gname}.kind must be \"off\" or \"sharpness\"")),
    };
    let end = s.uint("end")?;
    let c = SpanCopyConfig {
        salience: floats(ck, &format!("{NAME}_salience"), &[Some(v1)])?
            .data
            .clone(),
        query: mask(ck, &format!("{NAME}_query"), v1)?,
        skip: mask(ck, &format!("{NAME}_skip"), v1)?,
        end: u32::try_from(end).map_err(|_| Error::Format(format!("{}.end {end}", s.name)))?,
        read: SpanReadConfig {
            hops: s.uint("hops")? as usize,
            rho: s.real("rho")?,
            recency: s.real("recency")?,
            gate,
        },
        gamma: s.real("gamma")?,
        gamma_hi: s
            .opt("gamma_hi")
            .map(|g| super::fields::real(g, &format!("{}.gamma_hi", s.name)))
            .transpose()?,
        exclude_prefix: s.flag("exclude_prefix")?,
        carry: s.flag("carry")?,
        apply: match s.text("apply")? {
            "zero_sum" => Apply::ZeroSum,
            "log_linear" => Apply::LogLinear,
            x => {
                return bad(format!(
                    "{}.apply {x:?}: \"zero_sum\" or \"log_linear\"",
                    s.name
                ))
            }
        },
    };
    c.check()
        .map_err(|e| Error::Format(format!("{}: {e}", s.name)))?;
    Ok(c)
}
