//! Verification consumes reports. It cannot publish, rescore or reconstruct evidence.
use super::*;
impl Runner {
    pub(crate) fn verify_trace(&mut self, p: &Value, stop: &dyn Fn() -> bool) -> Result<Value> {
        only(p, &["telemetry", "input"])?;
        let mut old = p["telemetry"].clone();
        let op = old["operation"].as_str().ok_or("missing operation")?;
        if !matches!(
            op,
            "model.info"
                | "model.run"
                | "model.evaluate"
                | "benchmark.position"
                | "experiment.evidence"
                | "experiment.turn"
                | "experiment.step"
                | "experiment.verify"
        ) {
            return Err("only read observations can be replayed".into());
        }
        if old["pin"] != self.pin()
            || old["schema"] != "qlm.observation.v1"
            || old["engine"] != ENGINE
            || old["version"] != VERSION
        {
            return Err("incompatible observation or revision".into());
        }
        let mut input = p["input"].clone();
        if !input.is_object()
            || input.get("capture").is_some()
            || digest(&input) != old["input_sha256"]
        {
            return Err("supply exact input excluding capture".into());
        }
        input["capture"] = old["capture"].clone();
        let mut replay = self.execute(op, input, stop)?;
        for trace in [&mut old, &mut replay["telemetry"]] {
            trace
                .as_object_mut()
                .ok_or("missing observation")?
                .remove("elapsed_ns")
                .filter(Value::is_u64)
                .ok_or("missing elapsed time")?;
        }
        if old != replay["telemetry"] {
            return Err("observation differs from deterministic replay".into());
        }
        Ok(
            json!({"verified":true,"captured_only":old["truncated"]==true||old["sampled_out"]!=0,"result_sha256":old["result_sha256"]}),
        )
    }
}
pub(super) fn check_report(v: &Value) -> Result<()> {
    let mut tmp = v.clone();
    let expected = tmp
        .as_object_mut()
        .ok_or("expected report")?
        .remove("report_sha256")
        .ok_or("missing fingerprint")?;
    if expected != digest(&tmp)
        || !v["protocol"].is_string()
        || v["engine"] != ENGINE
        || v["version"] != VERSION
        || v["pin"].as_str().is_none_or(|p| p.len() != 64)
    {
        return Err("unverified result or incompatible protocol, rerun evaluation".into());
    }
    Ok(())
}
/// Paired position deltas, positive when the target became more expensive.
pub fn compare(a: &Value, b: &Value) -> Result<Value> {
    check_report(a)?;
    check_report(b)?;
    if a["protocol"] != SUITE || b["protocol"] != SUITE {
        return panels::compare(a, b, None);
    }
    for k in ["vocabulary_pin", "population_sha256", "targets", "unknown"] {
        if a[k].is_null() || a[k] != b[k] {
            return Err(format!(
                "{k} mismatch, use identical vocabulary and ordered stories"
            ));
        }
    }
    let left = a["positions"].as_array().ok_or("missing positions")?;
    let right = b["positions"].as_array().ok_or("missing positions")?;
    if left.len() != right.len() {
        return Err("different coverage".into());
    }
    let mut out = vec![];
    let mut better = 0;
    let mut worse = 0;
    for (story, (x, y)) in left.iter().zip(right).enumerate() {
        let x = x.as_array().ok_or("invalid story")?;
        let y = y.as_array().ok_or("invalid story")?;
        if x.len() != y.len() {
            return Err("different target counts".into());
        }
        for (i, j) in x.iter().zip(y) {
            if (0..3).any(|k| i[k].as_u64().is_none() || i[k] != j[k]) {
                return Err("different position or outcome".into());
            }
            let delta = j[3][0].as_f64().ok_or("missing target bits")?
                - i[3][0].as_f64().ok_or("missing target bits")?;
            better += usize::from(delta < 0.);
            worse += usize::from(delta > 0.);
            out.push(json!([story, i[0], i[1], i[2], delta, i[3], j[3]]))
        }
    }
    if out.is_empty() || a["targets"] != out.len() {
        return Err("invalid target coverage".into());
    }
    Ok(
        json!({"left":a["pin"],"right":b["pin"],"improved":better,"degraded":worse,"unchanged":out.len()-better-worse,"positions":out}),
    )
}
