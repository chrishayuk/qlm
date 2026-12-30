//! Exact records are opaque to clients. Never sample a suffix by restarting the RNG.
use super::*;
use serde::Deserialize;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    user: String,
    assistant: String,
    checkpoint_id: String,
    sha256: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    history: Vec<History>,
    prompt: String,
    max_tokens: usize,
    seed: Option<u64>,
    limit: usize,
}
fn hash_id(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
impl Runner {
    fn turn(&mut self, p: &Value, stop: &dyn Fn() -> bool) -> Result<Value> {
        let t: Turn = parse(p.clone())?;
        if t.history.len() > 32 || t.prompt.is_empty() {
            return Err("require nonempty prompt, at most 32 prior turns".into());
        }
        let mut context = String::new();
        for h in t.history {
            if !hash_id(&h.sha256) || !hash_id(&h.checkpoint_id) || h.user.is_empty() {
                return Err("invalid history".into());
            }
            context.push_str(&h.user);
            if !h.assistant.is_empty() {
                context.push(' ');
                context.push_str(&h.assistant)
            }
            context.push(' ');
        }
        context.push_str(&t.prompt);
        let prediction = self.predict(
            &Request {
                prompt: context.clone(),
                steps: t.max_tokens,
                seed: t.seed,
                evidence_offset: 0,
                evidence_limit: t.limit,
            },
            stop,
        )?;
        let record=json!({"schema":"qlm.turn.v2","model":self.receipt_info(),"request":p,"context":context,"prediction":prediction}).to_string();
        if record.len() > 8 * 1024 * 1024 {
            return Err("receipt too large".into());
        }
        Ok(json!({"sha256":sha256(record.as_bytes()),"record":record}))
    }
    pub(crate) fn experiment(
        &mut self,
        op: &str,
        p: &Value,
        stop: &dyn Fn() -> bool,
    ) -> Result<Value> {
        if op == "experiment.turn" {
            return self.turn(p, stop);
        }
        let receipt = if op == "experiment.step" {
            only(p, &["receipt", "index", "offset", "limit"])?;
            &p["receipt"]
        } else {
            p
        };
        only(receipt, &["record", "sha256"])?;
        let bytes = receipt["record"].as_str().ok_or("missing record")?;
        if bytes.len() > 8 * 1024 * 1024 || sha256(bytes.as_bytes()) != receipt["sha256"] {
            return Err("invalid receipt digest".into());
        }
        let old: Value = serde_json::from_str(bytes).map_err(|e| e.to_string())?;
        if old["schema"] != "qlm.turn.v2" {
            return Err("unsupported turn schema".into());
        }
        let fresh = self.turn(&old["request"], stop)?;
        if op == "experiment.compare" {
            let new: Value =
                serde_json::from_str(fresh["record"].as_str().ok_or("missing record")?)
                    .map_err(|e| e.to_string())?;
            if old["prediction"]["forms"] != new["prediction"]["forms"]
                || old["context"] != new["context"]
            {
                return Err("incompatible ordered vocabulary or context".into());
            }
            return Ok(
                json!({"receipt":fresh,"baseline":"recorded","same_distribution":old["prediction"]["mass"]==new["prediction"]["mass"],"same_evidence":old["prediction"]["evidence"]==new["prediction"]["evidence"]}),
            );
        }
        if &fresh != receipt {
            return Err("replay differs, check pin, limits, version and exact output".into());
        }
        if op == "experiment.verify" {
            return Ok(json!({"verified":true,"sha256":receipt["sha256"]}));
        }
        let i: usize = parse(p["index"].clone())?;
        let steps = old["prediction"]["steps"]
            .as_array()
            .ok_or("missing steps")?;
        let draw = steps.get(i).ok_or("no such draw")?;
        let mut prefix = old["context"].as_str().ok_or("missing context")?.to_owned();
        for step in &steps[..i] {
            prefix.push(' ');
            prefix.push_str(step["form"].as_str().ok_or("missing form")?)
        }
        let prediction = value(self.predict(
            &Request {
                prompt: prefix.clone(),
                steps: 0,
                seed: None,
                evidence_offset: parse(p["offset"].clone())?,
                evidence_limit: parse(p["limit"].clone())?,
            },
            stop,
        )?)?;
        if prediction["row_pin"] != draw["row_pin"] || prediction["row_pin"].is_null() {
            return Err("prefix row could not be verified".into());
        }
        Ok(json!({"sha256":receipt["sha256"],"draw":draw,"prefix":prefix,"prediction":prediction}))
    }
}
