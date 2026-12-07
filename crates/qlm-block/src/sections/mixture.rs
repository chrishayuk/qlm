//! `config.mixture` (version 1): how the exact memory composes with the model, and log-linear
//! mask terms.
//!
//! ```text
//! {"version": 1,
//!  "exact": null
//!         | {"kind": "log_linear", "k_base": "0.7", "w": "0.3", "floor": "1e-30"}
//!         | {"kind": "linear", "floor": "1e-30", "bias": "-1.0", "coef": ["0.5", ...],
//!            "features": ["log_total:3", "log_types:2", ...]},
//!  "mask_terms": [{"g_unseen": "-1.77", "g_seen": "0.119", "after_end": E | null}, ...]}
//! mixture_mask_{i}   |u1 [V1]   the mask of term i
//! ```
//! A feature "log_total:L" is log(1 + total count), "log_types:L" log(1 + distinct next tokens),
//! of the history's context of L tokens in the exact memory ([`GateFeature`]).

use super::fields::{bad, dec, mask, real, Out, Sec};
use crate::mix::{ExactMix, Gate, GateFeature, MaskTerm};
use qlm_format::{Checkpoint, Error, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "mixture";

/// The mixture section: the exact memory's composition (with an exact memory section) and the
/// mask terms.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixture {
    pub exact: Option<ExactMix>,
    pub mask_terms: Vec<MaskTerm>,
}

fn feature_name(f: &GateFeature) -> String {
    match f {
        GateFeature::LogTotal(l) => format!("log_total:{l}"),
        GateFeature::LogTypes(l) => format!("log_types:{l}"),
    }
}

fn feature(s: &str) -> Result<GateFeature> {
    let parse = |l: &str| {
        l.parse::<usize>()
            .map_err(|_| Error::Format(format!("gate feature {s:?}: length {l:?}")))
    };
    match s.split_once(':') {
        Some(("log_total", l)) => Ok(GateFeature::LogTotal(parse(l)?)),
        Some(("log_types", l)) => Ok(GateFeature::LogTypes(parse(l)?)),
        _ => bad(format!("gate feature {s:?}: log_total:L or log_types:L")),
    }
}

pub(super) fn to_section(m: &Mixture, out: &mut Out) -> Value {
    let exact = match &m.exact {
        None => Value::Null,
        Some(ExactMix::LogLinear { k_base, w, floor }) => {
            json!({"kind": "log_linear", "k_base": dec(*k_base), "w": dec(*w), "floor": dec(*floor)})
        }
        Some(ExactMix::Linear {
            floor,
            gate,
            features,
        }) => json!({
            "kind": "linear", "floor": dec(*floor), "bias": dec(gate.bias),
            "coef": gate.coef.iter().map(|&c| dec(c)).collect::<Vec<_>>(),
            "features": features.iter().map(feature_name).collect::<Vec<_>>()}),
    };
    let terms: Vec<Value> = m
        .mask_terms
        .iter()
        .enumerate()
        .map(|(i, t)| {
            out.mask(&format!("{NAME}_mask_{i}"), &t.mask);
            json!({"g_unseen": dec(t.g_unseen), "g_seen": dec(t.g_seen), "after_end": t.after_end})
        })
        .collect();
    json!({"version": 1, "exact": exact, "mask_terms": terms})
}

fn exact_mix(v: &Value) -> Result<ExactMix> {
    let name = format!("config.{NAME}.exact");
    let kind = v.get("kind").and_then(Value::as_str);
    let m = match kind {
        Some("log_linear") => {
            let s = Sec::new(&name, v, &["kind", "k_base", "w", "floor"])?;
            ExactMix::LogLinear {
                k_base: s.real("k_base")?,
                w: s.real("w")?,
                floor: s.real("floor")?,
            }
        }
        Some("linear") => {
            let s = Sec::new(&name, v, &["kind", "floor", "bias", "coef", "features"])?;
            let list = |k: &str| {
                s.get(k)?
                    .as_array()
                    .ok_or(Error::Format(format!("{name}.{k} must be a list")))
            };
            let coef = list("coef")?
                .iter()
                .map(|c| real(c, &format!("{name}.coef")))
                .collect::<Result<_>>()?;
            let features = list("features")?
                .iter()
                .map(|f| feature(f.as_str().unwrap_or_default()))
                .collect::<Result<_>>()?;
            ExactMix::Linear {
                floor: s.real("floor")?,
                gate: Gate {
                    bias: s.real("bias")?,
                    coef,
                },
                features,
            }
        }
        _ => return bad(format!("{name}.kind must be \"log_linear\" or \"linear\"")),
    };
    m.check()
        .map_err(|e| Error::Format(format!("{name}: {e}")))?;
    Ok(m)
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value, v1: usize) -> Result<Mixture> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &["version", "exact", "mask_terms"],
    )?;
    let exact = s.opt("exact").map(exact_mix).transpose()?;
    let terms = s
        .get("mask_terms")?
        .as_array()
        .ok_or(Error::Format(format!(
            "{}.mask_terms must be a list",
            s.name
        )))?;
    let mut mask_terms = Vec::with_capacity(terms.len());
    for (i, t) in terms.iter().enumerate() {
        let ts = Sec::new(
            &format!("{}.mask_terms[{i}]", s.name),
            t,
            &["g_unseen", "g_seen", "after_end"],
        )?;
        let after_end =
            match ts.opt("after_end") {
                None => None,
                Some(e) => Some(e.as_u64().filter(|&e| e <= u32::MAX as u64).ok_or(
                    Error::Format(format!("{}.after_end must be a token id or null", ts.name)),
                )? as u32),
            };
        let term = MaskTerm {
            mask: mask(ck, &format!("{NAME}_mask_{i}"), v1)?,
            g_unseen: ts.real("g_unseen")?,
            g_seen: ts.real("g_seen")?,
            after_end,
        };
        term.check()
            .map_err(|e| Error::Format(format!("{}: {e}", ts.name)))?;
        mask_terms.push(term);
    }
    Ok(Mixture { exact, mask_terms })
}
