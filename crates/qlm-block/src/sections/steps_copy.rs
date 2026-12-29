//! The gated copy read's part of `config.steps` ([`crate::copy_read::CopyParams`]): operator `"copy_read"`.
//!
//! ```text
//! "read": {"words": V, "unknown": id, "sources": [mode name, ...], "state": S, "k": K, "a": A,
//!          "logit_clip": dec, "threshold": dec, "rates": [dec, ...], "delta_clip": dec, "copy_floor": dec,
//!          "entropy_floor": dec, "tiny": dec, "max_words": N,
//!          "state_row": TYPE, "evidence_row": TYPE, "label": TEXT, "fitted_under": MEANING}
//! "fitted_under" (the meaning the gate was fitted under) is absent from sections written before it was recorded;
//! those read as [`crate::copy_read::FITTED_BEFORE_RECORDED`].
//! arrays of step i, named steps_{i}_...  (F = 4 + rates features):
//!   mean <f8 [S]   projection <f8 [S, K]   address <f8 [2K, A]
//!   feature_mean <f8 [F]   feature_scale <f8 [F]   gate <f8 [F + 1]
//! ```

use super::fields::{dec, real, Out, Sec};
use super::steps::{list, NAME};
use crate::copy_read::CopyParams;
use crate::state::Mode;
use qlm_format::{Error, Result};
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
        "fitted_under": p.fitted_under,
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
            "fitted_under",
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
        fitted_under: match r.opt("fitted_under") {
            None => crate::copy_read::FITTED_BEFORE_RECORDED.to_string(),
            Some(v) => (v.as_str().map(str::to_string))
                .ok_or(Error::Format(format!("{name}.fitted_under must be text")))?,
        },
    };
    p.check()
        .map_err(|e| Error::Format(format!("{name}: {e}")))?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy section of one state column, one address column and no rates; `extra` adds or replaces fields.
    fn section(extra: Value) -> Value {
        let mut v = json!({"words": 3, "unknown": 2, "sources": ["observed"], "state": 1, "k": 1, "a": 1,
            "logit_clip": "8", "threshold": "0.5", "rates": [], "delta_clip": "4", "copy_floor": "0.000001",
            "entropy_floor": "-30", "tiny": "0.000000000001", "max_words": 16, "state_row": "block.x",
            "evidence_row": "prediction/names", "label": "copy"});
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    }

    fn arrays(_: &str, shape: &[usize]) -> Result<Vec<f64>> {
        Ok(vec![1.0; shape.iter().product()])
    }

    #[test]
    fn a_section_written_before_the_meaning_was_recorded_reads_as_copy_read_1() {
        let p = read("copy", &section(json!({})), 0, &arrays).unwrap();
        assert_eq!(p.fitted_under, crate::copy_read::FITTED_BEFORE_RECORDED);
        assert_eq!(p.fitted_under, "qlm-block/copy-read/1");
    }

    #[test]
    fn a_recorded_meaning_is_read_as_written_and_a_malformed_one_is_refused() {
        let now = crate::copy_read::COPY_READ_SEMANTICS;
        let p = read("copy", &section(json!({"fitted_under": now})), 0, &arrays).unwrap();
        assert_eq!(p.fitted_under, now);
        for bad in [
            json!(2),
            json!("copy-read/2"),
            json!("qlm-block/copy-read/x"),
        ] {
            assert!(read("copy", &section(json!({"fitted_under": bad})), 0, &arrays).is_err());
        }
    }

    #[test]
    fn dependency_provenance() {
        use crate::cycle::Operator;
        use crate::dependency_panel::{probe, Rows};
        let now = crate::copy_read::COPY_READ_SEMANTICS;
        let run = |v: &Value| -> std::result::Result<Rows, String> {
            let p = read("copy", &section(v.clone()), 0, &arrays).map_err(|e| format!("{e:?}"))?;
            let source = p.fitted_under.bytes().map(u64::from).collect();
            let op = crate::copy_read::CopyRead::new(p.into())?;
            let id = format!("{:?}", op.content())
                .bytes()
                .map(u64::from)
                .collect();
            Ok((source, id))
        };
        let effects = probe(
            "B5.9",
            "section.fitted_under",
            &json!({"fitted_under":now}),
            [
                json!({}),
                json!({"fitted_under":1}),
                json!({"fitted_under":"qlm-block/copy-read/1"}),
            ],
            |x, v| *x = v,
            run,
        );
        assert_eq!(effects[0], effects[2]);
        assert!(effects[1].starts_with("refused"));
    }
}
