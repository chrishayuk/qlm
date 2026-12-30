//! Reopen pinned results through Foundation. A matched observation describes
//! an execution. It does not establish a causal contribution or a learned edge.
use super::*;
use std::collections::BTreeMap;

pub(super) fn capabilities() -> serde_json::Map<String, Value> {
    serde_json::Map::from_iter([
        ("learning_version".into(), json!(1)),
        ("curve_version".into(), json!(1)),
        ("position_version".into(), json!(1)),
        ("evidence_pair_version".into(), json!(1)),
        ("pre_payload_reference".into(), json!(false)),
        ("storage_version".into(), json!(1)),
    ])
}
impl Runner {
    pub(super) fn position(&mut self, p: &Value, stop: &dyn Fn() -> bool) -> Result<Value> {
        only(
            p,
            &[
                "report", "stories", "story", "line", "slot", "offset", "limit",
            ],
        )?;
        let report = &p["report"];
        verification::check_report(report)?;
        if !self.pinned
            || report["pin"] != self.pin()
            || report["protocol"] != SUITE
            || report["vocabulary_pin"] != self.info()["vocabulary_pin"]
            || digest(&p["stories"]) != report["population_sha256"]
        {
            return Err(
                "require PATH@PIN and the original report, vocabulary and ordered stories".into(),
            );
        }
        let story: usize = parse(p["story"].clone())?;
        let line: usize = parse(p["line"].clone())?;
        let slot: usize = parse(p["slot"].clone())?;
        let text = p["stories"]
            .get(story)
            .and_then(Value::as_str)
            .ok_or("missing story")?;
        let (end, start, after) = self.model.target_span(text, line, slot)?;
        let offset = parse(p["offset"].clone())?;
        let limit = parse(p["limit"].clone())?;
        let request = Request {
            prompt: text[..end].to_owned(),
            seed: None,
            steps: 0,
            evidence_offset: offset,
            evidence_limit: limit,
        };
        let pred = self.predict(&request, stop)?;
        // A fingerprint detects changes but does not authenticate a report.
        // Foundation 2 scopes evaluation identities to each story. Verify the
        // selected story in full, retaining the original ordered population hash.
        let population = p["stories"].as_array().ok_or("missing stories")?;
        if population.len() > self.l.max_stories
            || report["positions"].as_array().map(Vec::len) != Some(population.len())
        {
            return Err("incompatible story count or budget".into());
        }
        let fresh = self
            .model
            .evaluate(&[text.to_owned()], &self.l, stop, &|_| {})?;
        if fresh["positions"][0] != report["positions"][story] {
            return Err("story differs from pinned evaluation".into());
        }
        let row = report["positions"][story]
            .as_array()
            .ok_or("missing positions")?
            .iter()
            .find(|r| r[0] == line && r[1] == slot)
            .ok_or("unscored coordinate")?;
        let outcome: usize = parse(row[2].clone())?;
        let mass = *pred.mass.get(outcome).ok_or("missing target outcome")?;
        let target = &text[start..after];
        if (outcome != 0 && pred.forms[outcome] != target) || row[3][0] != -mass.log2() {
            return Err("prefix and evaluation disagree".into());
        }
        Ok(
            json!({"schema":"qlm.position.v1","verification":"selected_story","pin":pred.pin,"report_sha256":report["report_sha256"],
            "population_sha256":report["population_sha256"],"story":story,"line":line,"slot":slot,
            "prompt":request.prompt,"prompt_bytes":end,"separator":&text[end..start],
            "target":target,"target_byte_range":[start,after],"outcome":outcome,"unknown":outcome==0,
            "mass":mass,"bits":row[3][0],"credit":{"top1":row[3][1],"top5":row[3][2],"top10":row[3][3]},
            "row_pin":pred.row_pin,"prediction":pred}),
        )
    }

    pub(super) fn prior_evidence(&mut self, p: &Value, stop: &dyn Fn() -> bool) -> Result<Value> {
        only(p, &["previous_pin", "prompt", "outcome", "limit"])?;
        let pin = p["previous_pin"].as_str().ok_or("missing previous_pin")?;
        if !self.pinned {
            return Err("use PATH@PIN".into());
        }
        let mut prior = Runner {
            model: Model::open(&self.path, Some(pin), &self.l)?,
            path: self.path.clone(),
            l: self.l.clone(),
            pinned: true,
        };
        self.evidence(
            &mut prior,
            p["prompt"].as_str().ok_or("missing prompt")?,
            parse(p["outcome"].clone())?,
            parse(p["limit"].clone())?,
            stop,
        )
    }

    /// Paired execution on the same prompt. Both runners must have explicit pins.
    /// Source coordinates across distinct archives are not proof of shared history.
    pub fn evidence(
        &mut self,
        prior: &mut Runner,
        prompt: &str,
        outcome: usize,
        limit: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<Value> {
        if !self.pinned || !prior.pinned {
            return Err("evidence comparison requires two explicit pins".into());
        }
        let req = Request {
            prompt: prompt.to_owned(),
            seed: None,
            steps: 0,
            evidence_offset: 0,
            evidence_limit: limit,
        };
        let left = prior.predict(&req, stop)?;
        let right = self.predict(&req, stop)?;
        if left.forms != right.forms || outcome >= left.forms.len() {
            return Err("incompatible ordered vocabulary or target".into());
        }
        let complete = |r: &Prediction| {
            r.evidence["total"] == r.evidence["items"].as_array().map_or(0, Vec::len)
        };
        let truncated = !complete(&left) || !complete(&right);
        let matching = if truncated {
            Value::Null
        } else {
            align(&left, &right, outcome, stop)?
        };
        let point = |r: &Prediction| {
            json!({"pin":r.pin,"row_pin":r.row_pin,"winner":r.ranked[0],
            "selected":outcome==r.ranked[0],"target_mass":r.mass[outcome],"mass":r.mass,"ranked":r.ranked,
            "evidence":r.evidence})
        };
        Ok(
            json!({"schema":"qlm.evidence_pair.v1","kind":"observation","engine":ENGINE,
            "prompt":prompt,"prompt_sha256":sha256(prompt.as_bytes()),"outcome":outcome,
            "forms":left.forms,"vocabulary_pin":self.info()["vocabulary_pin"],
            "left":point(&left),"right":point(&right),"mass_delta":right.mass[outcome]-left.mass[outcome],
            "truncated":truncated,"matched_uses":matching,
            "historical_identity":"coordinate agreement only","pre_payload_reference":null,
            "causal_effect":null,"individual_withdrawal":false}),
        )
    }
}

fn align(a: &Prediction, b: &Prediction, outcome: usize, stop: &dyn Fn() -> bool) -> Result<Value> {
    // The ordered addresses distinguish two uses even if the payload agrees.
    // Do not match page indexes or collapse multiple occurrences.
    let mut by_use = BTreeMap::<String, [Vec<usize>; 2]>::new();
    for (side, pred) in [a, b].iter().enumerate() {
        for (i, w) in pred.evidence["items"]
            .as_array()
            .ok_or("missing evidence")?
            .iter()
            .enumerate()
        {
            if stop() {
                return Err("cancelled".into());
            }
            if w["outcome"] == outcome {
                let key = json!([
                    w["definition"],
                    w["scope"],
                    w["target"],
                    w["uses"],
                    w["outcome"]
                ])
                .to_string();
                by_use.entry(key).or_default()[side].push(i);
            }
        }
    }
    let mut paired = Vec::new();
    for [left, right] in by_use.values() {
        for j in 0..left.len().max(right.len()) {
            let x = left.get(j);
            let y = right.get(j);
            let w = match x {
                Some(&i) => &a.evidence["items"][i],
                None => &b.evidence["items"][right[j]],
            };
            paired.push(json!({"scope":w["scope"],"definition":w["definition"],"left_index":x,"right_index":y,
                "same_prompt_occurrence":w["scope"]=="prompt"&&x.is_some()&&y.is_some(),
                "left_admitted":x.map(|&i|&a.evidence["items"][i]["admitted"]),
                "right_admitted":y.map(|&i|&b.evidence["items"][i]["admitted"])}));
        }
    }
    Ok(json!(paired))
}
