//! Sole model-facing boundary. All numerical and evidence decisions belong to Foundation.
mod catalogue;
mod experiment;
mod investigation;
mod learning;
mod panels;
mod verification;
pub use verification::compare;
mod observe;
pub use catalogue::catalogue;
use observe::Observer;
pub use observe::{Capture, Level};
#[cfg(feature = "foundation2")]
pub use qlm_foundation::foundation2;
use qlm_foundation::Model;
pub use qlm_foundation::ENGINE;
pub use qlm_foundation::{Limits, Prediction, Request};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub type Result<T> = std::result::Result<T, String>;
pub const SUITE: &str = "foundation.next.v1";
pub fn sha256(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn digest(v: &Value) -> String {
    let mut hasher = Sha256::new();
    serde_json::to_writer(&mut hasher, v).expect("a JSON value always serializes into SHA-256");
    format!("{:x}", hasher.finalize())
}
fn parse<T: DeserializeOwned>(v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| e.to_string())
}
fn value(v: impl Serialize) -> Result<Value> {
    serde_json::to_value(v).map_err(|e| e.to_string())
}
fn only(v: &Value, names: &[&str]) -> Result<()> {
    for k in v.as_object().ok_or("expected object")?.keys() {
        if !names.contains(&k.as_str()) {
            return Err(format!("unsupported parameter {k}"));
        }
    }
    Ok(())
}
fn take_capture(v: &mut Value) -> Result<Observer> {
    Observer::new(
        v.as_object_mut()
            .ok_or("expected object")?
            .remove("capture"),
    )
}
fn limits(l: &Limits) -> Result<()> {
    if l.max_stories == 0
        || l.max_tokens == 0
        || l.max_stories > 10000
        || l.max_tokens > 3000000
        || l.max_steps > 1024
        || l.max_evidence > 4096
    {
        return Err("invalid runtime limits".into());
    }
    Ok(())
}
pub fn budgets(v: Value) -> Result<Limits> {
    only(
        &v,
        &["max_tokens", "max_steps", "max_evidence", "max_stories"],
    )?;
    let l = parse(v)?;
    limits(&l)?;
    Ok(l)
}
pub fn locator(s: &str) -> Result<(&Path, Option<&str>)> {
    let (name, pin) = s.rsplit_once('@').map_or((s, None), |(p, r)| (p, Some(r)));
    if name.is_empty()
        || pin.is_some_and(|p| {
            p.len() != 64
                || !p
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
    {
        return Err("expected PATH or PATH@lowercase-pin".into());
    }
    Ok((Path::new(name), pin))
}
/// A prepared model. The handle retains the selected revision until explicit publication.
pub struct Runner {
    path: std::path::PathBuf,
    model: Model,
    l: Limits,
    pinned: bool,
}
impl Runner {
    pub fn open(source: &str, l: Limits) -> Result<Self> {
        limits(&l)?;
        let (path, pin) = locator(source)?;
        Ok(Self {
            path: path.to_owned(),
            model: Model::open(path, pin, &l)?,
            l,
            pinned: pin.is_some(),
        })
    }
    pub fn pin(&self) -> String {
        self.model.pin()
    }
    pub fn train(
        path: &Path,
        l: Limits,
        mut params: Value,
        stop: &dyn Fn() -> bool,
    ) -> Result<(Self, Value)> {
        limits(&l)?;
        let obs = take_capture(&mut params)?;
        only(&params, &["stories"])?;
        let docs: Vec<String> = parse(params["stories"].clone())?;
        let model = Model::train(path, &docs, &l, stop, &|e| obs.progress(e))?;
        let runner = Self {
            path: path.to_owned(),
            model,
            l,
            pinned: true,
        };
        let mut info = runner.info();
        info["training"] = qlm_foundation::training_provenance();
        info["population_sha256"] = json!(digest(&params["stories"]));
        let reply = obs.finish("model.train", None, runner.pin(), &params, info);
        Ok((runner, reply))
    }
    pub fn info(&self) -> Value {
        let mut metadata = self.receipt_info();
        metadata["capabilities"]
            .as_object_mut()
            .unwrap()
            .extend(investigation::capabilities());
        metadata
    }

    // The exact model metadata sealed into qlm.turn.v2 is stable. Adding a
    // read operation must not invalidate an earlier transcript.
    fn receipt_info(&self) -> Value {
        let mut v = self.model.info();
        v["schema"] = json!("qlm.runtime.v1");
        v["engine"] = json!(ENGINE);
        v["version"] = json!(VERSION);
        v["limits"] = json!(self.l);
        v["capabilities"] = json!({"text_completion":true,"instruction_tuned":false,"transcript":"literal_space","telemetry_version":1,"evidence_version":2,"experiment_version":1,"catalogue_version":1,"cancellation":true,"authority":"joint_and_dependents","per_use":false,"target_filter":false,"benchmark":SUITE});
        v
    }
    pub fn predict(&mut self, r: &Request, stop: &dyn Fn() -> bool) -> Result<Prediction> {
        self.model.predict(r, &self.l, stop)
    }
    fn prediction(&mut self, p: Value, stop: &dyn Fn() -> bool) -> Result<Value> {
        only(
            &p,
            &[
                "prompt",
                "steps",
                "seed",
                "evidence_offset",
                "evidence_limit",
            ],
        )?;
        value(self.predict(&parse(p)?, stop)?)
    }
    /// Read operations available on every transport. Mutation requires an explicit local call.
    pub fn execute(
        &mut self,
        method: &str,
        mut p: Value,
        stop: &dyn Fn() -> bool,
    ) -> Result<Value> {
        if stop() {
            return Err("cancelled".into());
        }
        let o = take_capture(&mut p)?;
        let result = match method {
            "model.info" => {
                only(&p, &[])?;
                self.info()
            }
            "benchmark.catalogue" => {
                only(&p, &[])?;
                catalogue()?
            }
            "model.learning" => {
                only(&p, &[])?;
                self.learning()?
            }
            "benchmark.curve" => self.curve(&p, stop)?,
            "benchmark.position" => self.position(&p, stop)?,
            "experiment.evidence" => self.prior_evidence(&p, stop)?,
            "model.resources" => {
                only(&p, &[])?;
                let mut storage = self.model.storage()?;
                storage["selected_pin"] = json!(self.pin());
                storage
            }
            "model.run" => self.prediction(p.clone(), stop)?,
            "observation.verify" => self.verify_trace(&p, stop)?,
            "benchmark.compare" if p.get("fixture").is_some() => {
                only(&p, &["left", "right", "fixture"])?;
                verification::check_report(&p["left"])?;
                verification::check_report(&p["right"])?;
                panels::compare(&p["left"], &p["right"], p.get("fixture"))?
            }
            "benchmark.compare" => {
                only(&p, &["left", "right"])?;
                compare(&p["left"], &p["right"])?
            }
            "model.evaluate" if p.get("suite").is_some_and(|s| s != SUITE) => {
                self.panel(&p, &o, stop)?
            }
            "model.evaluate" => {
                only(&p, &["stories", "suite"])?;
                let docs: Vec<String> = parse(p["stories"].clone())?;
                let mut panel = self
                    .model
                    .evaluate(&docs, &self.l, stop, &|e| o.progress(e))?;
                panel["population_sha256"] = json!(digest(&p["stories"]));
                panel["protocol"] = json!(SUITE);
                panel["engine"] = json!(ENGINE);
                panel["version"] = json!(VERSION);
                panel["report_sha256"] = json!(digest(&panel));
                panel
            }
            "experiment.turn" | "experiment.verify" | "experiment.step" | "experiment.compare" => {
                self.experiment(method, &p, stop)?
            }
            _ => return Err("unknown method".into()),
        };
        if stop() {
            return Err("cancelled".into());
        }
        Ok(o.finish(method, None, self.pin(), &p, result))
    }
    pub fn publish(
        &mut self,
        method: &str,
        mut p: Value,
        stop: &dyn Fn() -> bool,
    ) -> Result<Value> {
        if !self.pinned {
            return Err("publication requires PATH@PIN".into());
        }
        let o = take_capture(&mut p)?;
        let parent = self.pin();
        match method {
            "model.append" => {
                only(&p, &["stories"])?;
                let docs: Vec<String> = parse(p["stories"].clone())?;
                self.model
                    .append(&docs, &self.l, stop, &|e| o.progress(e))?;
            }
            "model.authority" => {
                only(&p, &["enabled"])?;
                self.model
                    .set_authority(parse(p["enabled"].clone())?, &self.l, stop)?;
            }
            _ => return Err("unknown publication".into()),
        }
        let mut v = self.info();
        v["parent"] = json!(parent);
        if p.get("stories").is_some() {
            v["training"] = qlm_foundation::training_provenance();
            v["append_sha256"] = json!(digest(&p["stories"]))
        }
        Ok(o.finish(method, Some(parent), self.pin(), &p, v))
    }
}

#[cfg(feature = "foundation2")]
pub mod tokenization;
