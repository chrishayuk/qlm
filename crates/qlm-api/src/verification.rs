//! Verification consumes reports. It cannot publish, rescore or reconstruct evidence.
use super::*;
use qlm_foundation::qualification::paired;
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
    let mut positions = Vec::new();
    let m = paired(a, b, |story, i, j, delta| {
        positions.push(json!([story, i[0], i[1], i[2], delta, i[3], j[3]]))
    })?;
    Ok(
        json!({"left":a["pin"],"right":b["pin"],"improved":m.improved,"degraded":m.degraded,"unchanged":m.equal,"positions":positions}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(positions: Value) -> Value {
        let mut r = json!({"protocol":SUITE,"engine":ENGINE,"version":VERSION,"pin":"a".repeat(64),
            "population_sha256":"p","vocabulary_pin":"v","targets":3,"unknown":0,
            "positions":positions});
        r["report_sha256"] = json!(digest(&r));
        r
    }

    #[test]
    fn matched_bits_keep_loss_sign_and_story_scope() {
        let a = score(json!([
            [[0, 1, 7, [2.]], [0, 2, 7, [3.]]],
            [[0, 1, 7, [4.]]]
        ]));
        let b = score(json!([
            [[0, 1, 7, [1.]], [0, 2, 7, [3.]]],
            [[0, 1, 7, [6.]]]
        ]));
        let report = compare(&a, &b).unwrap();
        assert_eq!(report["improved"], 1);
        assert_eq!(report["degraded"], 1);
        assert_eq!(report["unchanged"], 1);
        assert_eq!(report["positions"][0][4], -1.);
        assert_eq!(report["positions"][2][4], 2.);
        let m = paired(&a, &b, |_, _, _, _| {}).unwrap();
        assert_eq!((m.gross_gain, m.gross_loss), (1., 2.));
        let duplicate = score(json!([
            [[0, 1, 7, [2.]], [0, 1, 8, [3.]]],
            [[0, 1, 7, [4.]]]
        ]));
        assert!(compare(&duplicate, &duplicate).is_err());
        let wrong = score(json!([
            [[0, 1, 8, [2.]], [0, 2, 7, [3.]]],
            [[0, 1, 7, [4.]]]
        ]));
        assert!(compare(&a, &wrong).is_err());
    }
}
