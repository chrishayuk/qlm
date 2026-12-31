//! Measures observed work separately from declared limits and predictive outcomes.
use super::*;

impl Runner {
    pub(super) fn learning(&self) -> Result<Value> {
        let info = self.info();
        let policy = &info["learner"]["policy"];
        let rules = policy["rules"]
            .as_array()
            .ok_or("missing Foundation search report")?;
        let candidates = rules
            .iter()
            .map(|r| r["candidates"].as_u64().ok_or("missing candidate count"))
            .sum::<std::result::Result<u64, _>>()?;
        let active = rules.iter().filter(|r| r["active"] == true).count();
        let mut v = json!({"schema":"qlm.learning.v1","engine":ENGINE,"version":VERSION,"pin":self.pin(),
            "vocabulary_pin":info["vocabulary_pin"],"stories":info["stories"],"tokens":info["tokens"],
            "enabled":info["enabled"],"policy":policy,"scope":"extension searches only",
            "extension_candidates":candidates,"reported_extension_decisions":rules.len(),
            "qualified_extensions":active,"first_address_candidates":null,"qualification_attempts":null,
            "reused_programs":null,"reused_priorities":null,"retained_programs":null,
            "discovery_ns":null,"pre_payload_references":null});
        v["learning_sha256"] = json!(digest(&v));
        Ok(v)
    }

    pub(super) fn curve(&self, p: &Value, stop: &dyn Fn() -> bool) -> Result<Value> {
        only(p, &["points"])?;
        let points = p["points"].as_array().ok_or("expected ordered points")?;
        if !(2..=32).contains(&points.len()) {
            return Err("require 2 to 32 ordered points".into());
        }
        let mut out = vec![];
        let mut pairs = vec![];
        let mut last = None;
        for point in points {
            if stop() {
                return Err("cancelled".into());
            }
            only(point, &["report", "learning"])?;
            let report = &point["report"];
            verification::check_report(report)?;
            let mut learning = point["learning"].clone();
            let hash = learning
                .as_object_mut()
                .ok_or("missing learning record")?
                .remove("learning_sha256")
                .ok_or("missing learning fingerprint")?;
            if hash != digest(&learning)
                || learning["schema"] != "qlm.learning.v1"
                || report["protocol"] != SUITE
                || ["engine", "version", "pin", "vocabulary_pin"]
                    .iter()
                    .any(|k| learning[*k].is_null() || learning[*k] != report[*k])
            {
                return Err("incompatible or altered learning and score records".into());
            }
            let stories = learning["stories"]
                .as_u64()
                .ok_or("missing training count")?;
            if stories == 0 || stories > self.l.max_stories as u64 {
                return Err("story count outside budget".into());
            }
            let targets = report["targets"]
                .as_u64()
                .filter(|&n| n > 0 && n <= self.l.max_tokens as u64)
                .ok_or("invalid target count or token budget")?;
            if let Some((count, prev)) = last {
                if count >= stories {
                    return Err("order by strictly increasing training count".into());
                }
                // A curve needs totals only. Avoid constructing and parsing the
                // complete public per-position comparison a second time.
                let (mut kept, mut gained, mut dropped) = (0, 0, 0);
                let m = qlm_foundation::qualification::paired(prev, report, |_, a, b, _| {
                    match (a[3][1] == 1., b[3][1] == 1.) {
                        (true, true) => kept += 1,
                        (true, false) => dropped += 1,
                        (false, true) => gained += 1,
                        _ => (),
                    }
                })?;
                let (saved, lost) = (m.gross_gain, m.gross_loss);
                pairs.push(json!({"left":prev["pin"],"right":report["pin"],
                    "improved":m.improved,"degraded":m.degraded,"unchanged":m.equal,
                    "gross_bits_saved":saved,"gross_bits_lost":lost,
                    "net_bits_saved_per_added_story":(saved-lost)/(stories-count) as f64,
                    "full_top1_credit_retained":kept,"full_top1_credit_lost":dropped,"full_top1_credit_gained":gained}));
            }
            last = Some((stories, report));
            out.push(json!({"pin":report["pin"],"stories":stories,"tokens":learning["tokens"],
                "bits":report["bits"],"top1":report["top1"],"top5":report["top5"],"top10":report["top10"],
                "perplexity":report["perplexity"],"targets":targets,"unknown":report["unknown"],
                "extension_candidates":learning["extension_candidates"],"qualified_extensions":learning["qualified_extensions"],
                "evaluation_inspected":report["inspected"],"report_sha256":report["report_sha256"],"learning_sha256":hash}));
        }
        Ok(
            json!({"schema":"qlm.curve.v1","protocol":SUITE,"population_sha256":points[0]["report"]["population_sha256"],
            "vocabulary_pin":points[0]["report"]["vocabulary_pin"],"points":out,"pairs":pairs,
            "training_lineage_verified":false,"interpretation":"observed outcome changes per additional training story"}),
        )
    }
}
