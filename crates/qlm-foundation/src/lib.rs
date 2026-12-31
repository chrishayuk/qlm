//! QLM Foundation. Language computation and model semantics. Applications use qlm-api.
#[cfg(feature = "foundation2")]
pub mod foundation2;
mod learner;
mod persistence;
pub use persistence::{Decision, Occurrence};
pub mod qualification;
use knotrail::pin;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
pub const ENGINE: &str = "qlm-foundation/2";
const FIRST_ADDRESS_RULE: &str = "prefix-frequency-v1";
/// Describe the trainer of this build. A stored revision records its own provenance.
pub fn training_provenance() -> Report {
    json!({
        "foundation_version": env!("CARGO_PKG_VERSION"),
        "first_address_rule": FIRST_ADDRESS_RULE
    })
}

pub type Error = String;
pub type Event = Value;
pub type Report = Value;
type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Limits {
    pub max_stories: usize,
    pub max_tokens: usize,
    pub max_steps: usize,
    pub max_evidence: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    pub prompt: String,
    pub steps: usize,
    pub seed: Option<u64>,
    pub evidence_offset: usize,
    pub evidence_limit: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    pub pin: String,
    pub continuation: String,
    pub ranked: Vec<usize>,
    pub row_pin: String,
    pub forms: Vec<String>,
    pub mass: Vec<f64>,
    pub steps: Vec<Value>,
    pub stop: String,
    pub evidence: Value,
}

pub struct Model {
    path: PathBuf,
    revision: knotrail::Pin,
    n: usize,
    tokens: usize,
    enabled: bool,
    engine: learner::Engine,
}
fn check(stop: &dyn Fn() -> bool) -> Result<()> {
    if stop() {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}
fn hex(p: knotrail::Pin) -> String {
    p.iter().map(|x| format!("{x:02x}")).collect()
}
fn validate(docs: &[String], limits: &Limits, training: bool) -> Result<usize> {
    if docs.is_empty()
        || docs.len() > limits.max_stories.min(10000)
        || (training && (docs.len() < 100 || !docs.len().is_multiple_of(20)))
    {
        return Err("invalid story count or budget".into());
    }
    let mut n = 0;
    let mut forms = std::collections::BTreeSet::new();
    for d in docs {
        if d.contains('\0') || d.trim().is_empty() || d.len() > 60000 {
            return Err("invalid story".into());
        }
        for line in d.split('\n') {
            let mut count = 0;
            for word in line.split_ascii_whitespace() {
                n += 1;
                count += 1;
                if count > 2048 || n > limits.max_tokens.min(3_000_000) {
                    return Err("token budget exceeded".into());
                }
                if training {
                    forms.insert(word);
                }
                if forms.len() > 60000 || word == "<UNK>" {
                    return Err("invalid or excessive lexical forms".into());
                }
            }
        }
    }
    if training
        && docs
            .chunks(20)
            .any(|v| v.iter().map(|x| 1 + x.len()).sum::<usize>() > 65000)
    {
        return Err("observation block too large".into());
    }
    Ok(n)
}
impl Model {
    pub fn pin(&self) -> String {
        hex(self.revision)
    }
    fn vocabulary_pin(&self) -> String {
        hex(pin(self.engine.forms().join("\0").as_bytes()))
    }
    pub fn info(&self) -> Report {
        json!({"engine":ENGINE,"vocabulary_pin":self.vocabulary_pin(),"pin":self.pin(),"stories":self.n,"tokens":self.tokens,"enabled":self.enabled,"learner":self.engine.info()})
    }
    pub fn predict(
        &mut self,
        r: &Request,
        l: &Limits,
        stop: &dyn Fn() -> bool,
    ) -> Result<Prediction> {
        check(stop)?;
        if r.steps > l.max_steps.min(1024)
            || r.evidence_limit > l.max_evidence.min(4096)
            || r.prompt.contains('\0')
            || r.prompt.len() > 65536
            || r.prompt.split_ascii_whitespace().count() + r.steps > l.max_tokens.min(4096)
        {
            return Err("request exceeds bounds".into());
        }
        let mut text = r.prompt.clone();
        let (mass, evidence) =
            self.engine
                .prompt(&text, r.evidence_offset, r.evidence_limit, false);
        let forms = self.engine.forms().to_vec();
        let mut steps = vec![];
        let mut reason = if r.steps == 0 { "prediction" } else { "limit" };
        let mut state = r.seed;
        for i in 0..r.steps {
            check(stop)?;
            let row = if i == 0 {
                mass.clone()
            } else {
                self.engine.prompt(&text, 0, 0, false).0
            };
            let id = if let Some(z) = state.as_mut() {
                *z = z.wrapping_add(0x9e3779b97f4a7c15);
                let mut x = *z;
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                let u = ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
                let mut sum = 0.;
                row.iter()
                    .position(|p| {
                        sum += p;
                        sum > u
                    })
                    .unwrap_or(row.len() - 1)
            } else {
                (0..row.len())
                    .reduce(|a, b| if row[b] > row[a] { b } else { a })
                    .ok_or("empty row")?
            };
            steps.push(json!({"index":i,"outcome":id,"form":forms[id],"probability":row[id],"row_pin":hex(pin(&serde_json::to_vec(&row).map_err(|e|e.to_string())?))}));
            if id == 0 {
                reason = "unknown";
                break;
            }
            text.push(' ');
            text.push_str(&forms[id]);
        }
        let mut ranked = (0..mass.len()).collect::<Vec<_>>();
        ranked.sort_by(|&a, &b| mass[b].total_cmp(&mass[a]));
        check(stop)?;
        Ok(Prediction {
            continuation: text[r.prompt.len()..].trim_start().to_owned(),
            ranked,
            row_pin: hex(pin(&serde_json::to_vec(&mass).map_err(|e| e.to_string())?)),
            pin: self.pin(),
            forms,
            mass,
            steps,
            stop: reason.into(),
            evidence,
        })
    }
    /// Locate an evaluation target in the exact UTF-8 story. The prompt ends
    /// after the preceding form. Preserve the original separating bytes separately.
    pub fn target_span(
        &self,
        story: &str,
        line: usize,
        slot: usize,
    ) -> Result<(usize, usize, usize)> {
        if story.len() > 60000 || slot == 0 || slot >= 2048 || story.contains('\0') {
            return Err("invalid story or target slot".into());
        }
        let text = story.split('\n').nth(line).ok_or("line outside story")?;
        let mut forms = text.split_ascii_whitespace();
        let previous = forms.nth(slot - 1).ok_or("missing preceding form")?;
        let target = forms.next().ok_or("slot outside line")?;
        let offset = |s: &str| s.as_ptr() as usize - story.as_ptr() as usize;
        Ok((
            offset(previous) + previous.len(),
            offset(target),
            offset(target) + target.len(),
        ))
    }
    pub fn evaluate(
        &mut self,
        docs: &[String],
        l: &Limits,
        stop: &dyn Fn() -> bool,
        emit: &dyn Fn(Event),
    ) -> Result<Report> {
        validate(docs, l, false)?;
        let mut result = self.engine.evaluate(docs, stop, emit)?;
        result["vocabulary_pin"] = json!(self.vocabulary_pin());
        result["pin"] = json!(self.pin());
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
