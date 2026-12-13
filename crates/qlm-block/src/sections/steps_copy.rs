//! The gated copy read's part of `config.steps` ([`crate::copy_read::CopyParams`]): operator `"copy_read"`.
//!
//! ```text
//! "read": {"words": V, "unknown": id, "sources": [mode name, ...], "state": S, "k": K, "a": A,
//!          "logit_clip": dec, "threshold": dec, "rates": [dec, ...], "delta_clip": dec, "copy_floor": dec,
//!          "entropy_floor": dec, "tiny": dec, "max_words": N,
//!          "state_row": TYPE, "evidence_row": TYPE, "label": TEXT}
//! arrays of step i, named steps_{i}_...  (F = 4 + rates features):
//!   mean <f8 [S]   projection <f8 [S, K]   address <f8 [2K, A]
//!   feature_mean <f8 [F]   feature_scale <f8 [F]   gate <f8 [F + 1]
//! ```

use super::fields::{dec, real, Out, Sec};
use super::steps::{list, NAME};
use crate::copy_read::CopyParams;
use qlm_format::{Error, Result};
use qlm_wgraph::Mode;
use serde_json::{json, Value};

pub(super) fn write(p: &CopyParams, i: usize, out: &mut Out) -> Value {
    let f = p.features();
    let mut put = |k: &str, shape: Vec<usize>, data: &[f64]| {
        out.float(&format!("{NAME}_{i}_{k}"), shape, data.to_vec())
    };
    put("mean", vec![p.state], &p.mean);
    put("projection", vec![p.state, p.k], &p.projection);
    put("address", vec![2 * p.k, p.a], &p.address);
    put("feature_mean", vec![f], &p.feature_mean);
    put("feature_scale", vec![f], &p.feature_scale);
    put("gate", vec![f + 1], &p.gate);
    json!({
        "words": p.words, "unknown": p.unknown,
        "sources": p.sources.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "state": p.state, "k": p.k, "a": p.a,
        "logit_clip": dec(p.logit_clip), "threshold": dec(p.threshold),
        "rates": p.rates.iter().map(|&x| dec(x)).collect::<Vec<_>>(),
        "delta_clip": dec(p.delta_clip), "copy_floor": dec(p.copy_floor),
        "entropy_floor": dec(p.entropy_floor), "tiny": dec(p.tiny),
        "max_words": p.max_words,
        "state_row": p.state_row, "evidence_row": p.evidence_row, "label": p.label,
    })
}

pub(super) fn read(
    name: &str,
    v: &Value,
    i: usize,
    array: &dyn Fn(&str, &[usize]) -> Result<Vec<f64>>,
) -> Result<CopyParams> {
    let r = Sec::new(
        name,
        v,
        &[
            "words",
            "unknown",
            "sources",
            "state",
            "k",
            "a",
            "logit_clip",
            "threshold",
            "rates",
            "delta_clip",
            "copy_floor",
            "entropy_floor",
            "tiny",
            "max_words",
            "state_row",
            "evidence_row",
            "label",
        ],
    )?;
    let n = |k: &str| r.uint(k).map(|x| x as usize);
    let (state, k, a) = (n("state")?, n("k")?, n("a")?);
    let rates = (list(&r, "rates")?.iter())
        .map(|x| real(x, &format!("{name}.rates")))
        .collect::<Result<Vec<f64>>>()?;
    let f = crate::copy_read::FIXED_FEATURES + rates.len();
    let sources = (list(&r, "sources")?.iter())
        .map(|o| o.as_str().and_then(Mode::from_name))
        .collect::<Option<Vec<Mode>>>()
        .ok_or(Error::Format(format!(
            "{name}.sources must be origin names"
        )))?;
    let get = |key: &str, shape: &[usize]| array(&format!("{NAME}_{i}_{key}"), shape);
    let p = CopyParams {
        words: n("words")?,
        unknown: n("unknown")? as u32,
        sources,
        state,
        mean: get("mean", &[state])?,
        projection: get("projection", &[state, k])?,
        k,
        address: get("address", &[2 * k, a])?,
        a,
        feature_mean: get("feature_mean", &[f])?,
        feature_scale: get("feature_scale", &[f])?,
        gate: get("gate", &[f + 1])?,
        logit_clip: r.real("logit_clip")?,
        threshold: r.real("threshold")?,
        rates,
        delta_clip: r.real("delta_clip")?,
        copy_floor: r.real("copy_floor")?,
        entropy_floor: r.real("entropy_floor")?,
        tiny: r.real("tiny")?,
        max_words: n("max_words")?,
        state_row: r.text("state_row")?.to_string(),
        evidence_row: r.text("evidence_row")?.to_string(),
        label: r.text("label")?.to_string(),
    };
    p.check()
        .map_err(|e| Error::Format(format!("{name}: {e}")))?;
    Ok(p)
}
