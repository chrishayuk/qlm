//! Bounded observations. Never call a learner from this module.
use crate::*;
use serde::Deserialize;
use std::{cell::RefCell, time::Instant};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialOrd, Ord, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum Level {
    Off,
    Summary,
    Profile,
    Trace,
    Research,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Capture {
    pub level: Level,
    pub experiment: String,
    pub request: String,
    pub max_events: usize,
    pub max_bytes: usize,
    pub every: usize,
    #[serde(default)]
    pub kinds: Vec<String>,
    #[serde(default)]
    pub outcome: Option<usize>,
    #[serde(default)]
    pub story: Option<usize>,
}
#[derive(Default)]
struct Buffer {
    events: Vec<Value>,
    matched: usize,
    bytes: usize,
    omitted: usize,
    dropped: usize,
    progress: usize,
    fit: Vec<Value>,
}
struct Active {
    c: Capture,
    buf: RefCell<Buffer>,
    start: Instant,
}
pub(crate) struct Observer(Option<Active>);
impl Observer {
    pub fn new(v: Option<Value>) -> Result<Self> {
        let Some(value) = v else {
            return Ok(Self(None));
        };
        let c: Capture = parse(value)?;
        if c.level == Level::Off {
            return Ok(Self(None));
        }
        if [&c.experiment, &c.request]
            .iter()
            .any(|s| s.is_empty() || s.len() > 128)
            || !(1..=8192).contains(&c.max_events)
            || !(1..=8388608).contains(&c.max_bytes)
            || c.every == 0
            || c.kinds.len() > 32
            || c.kinds.iter().any(|s| {
                !matches!(
                    s.as_str(),
                    "span"
                        | "position"
                        | "draw"
                        | "distribution"
                        | "witness"
                        | "qualification"
                        | "intervention"
                        | "progress"
                        | "computation"
                        | "replay"
                )
            })
        {
            return Err("invalid capture bounds, identifier or event filter".into());
        }
        Ok(Self(Some(Active {
            c,
            buf: RefCell::default(),
            start: Instant::now(),
        })))
    }
    fn event(&self, min: Level, kind: &str, data: impl FnOnce() -> Value) {
        let Some(a) = &self.0 else { return };
        let c = &a.c;
        if c.level < min || (!c.kinds.is_empty() && !c.kinds.iter().any(|x| x == kind)) {
            return;
        }
        let mut b = a.buf.borrow_mut();
        let seq = b.matched;
        b.matched += 1;
        if !seq.is_multiple_of(c.every) {
            b.omitted += 1;
            return;
        }
        if b.dropped > 0 || b.events.len() >= c.max_events || b.bytes >= c.max_bytes {
            b.dropped += 1;
            return;
        }
        let e = json!({"seq":seq,"kind":kind,"data":data()});
        let charge = e.to_string().len() + 1;
        if charge > c.max_bytes - b.bytes {
            b.dropped += 1;
            return;
        }
        b.bytes += charge;
        b.events.push(e)
    }
    pub fn progress(&self, v: Value) {
        if let Some(a) = &self.0 {
            a.buf.borrow_mut().progress += 1;
            if matches!(
                v["stage"].as_str(),
                Some("direction" | "discovery" | "publish")
            ) {
                let mut b = a.buf.borrow_mut();
                if b.fit.len() < 3 {
                    b.fit
                        .push(json!({"elapsed_ns":a.start.elapsed().as_nanos() as u64,"event":v}));
                }
            }
            self.event(Level::Profile, "progress", || v)
        }
    }
    pub fn finish(
        self,
        op: &str,
        parent: Option<String>,
        pin: String,
        request: &Value,
        result: Value,
    ) -> Value {
        let Some(a) = &self.0 else {
            let mut out = json!({});
            out["result"] = result;
            return out;
        };
        let ns = a.start.elapsed().as_nanos() as u64;
        self.event(
            Level::Profile,
            "span",
            || json!({"operation":op,"clock":"elapsed_ns"}),
        );
        let c = &a.c;
        let recorded = if c.level >= Level::Trace && op == "experiment.turn" {
            result["record"]
                .as_str()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
        } else {
            None
        };
        let run = if let Some(v) = &recorded {
            &v["prediction"]
        } else if result["prediction"].is_object() {
            &result["prediction"]
        } else {
            &result
        };
        let ev = &run["evidence"];
        if op == "model.authority" {
            self.event(Level::Trace,"intervention",||json!({"before":parent,"after":pin,"enabled":result["enabled"],"scope":"joint_and_dependents"}))
        }
        if op.starts_with("experiment.") {
            self.event(
                Level::Trace,
                "replay",
                || json!({"operation":op,"receipt":result["sha256"]}),
            )
        }
        if c.level >= Level::Trace {
            if let Some(row) = run["mass"].as_array() {
                self.event(Level::Trace,"distribution",||match c.outcome{
       Some(i)=>json!({"outcome":i,"mass":row.get(i),"form":run["forms"].get(i),"row_pin":run["row_pin"]}),
       None=>json!({"mass":row,"forms":run["forms"],"row_pin":run["row_pin"]})
     });
                for draw in run["steps"].as_array().into_iter().flatten() {
                    if c.outcome.is_none_or(|i| draw["outcome"] == i) {
                        self.event(Level::Trace, "draw", || draw.clone())
                    }
                }
                for item in ev["items"].as_array().into_iter().flatten() {
                    if c.outcome.is_none_or(|i| item["outcome"] == i) {
                        self.event(Level::Trace, "witness", || item.clone())
                    }
                }
                self.event(Level::Trace, "computation", || {
                    json!({"stages":ev["stages"],"enabled":ev["enabled"],"inspected":ev["inspected"],"semantics":"intermediate_top_outcomes"})
                });
            }
            for (i, doc) in result["positions"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                if c.story.is_some_and(|s| s != i) {
                    continue;
                }
                for row in doc.as_array().into_iter().flatten() {
                    if c.outcome.is_none_or(|y| row[2] == y) {
                        self.event(Level::Trace, "position", || json!({"story":i,"target":row}))
                    }
                }
            }
            let policy = if ev["policy"].is_object() {
                &ev["policy"]
            } else {
                &result["learner"]["policy"]
            };
            if !policy.is_null() {
                self.event(Level::Research, "qualification", || policy.clone())
            }
        }
        let mut b = a.buf.borrow_mut();
        let mut observation = json!({"schema":"qlm.observation.v1","operation":op,"engine":ENGINE,"version":VERSION,"capture":c,"pin":pin,"parent":parent,"input_sha256":digest(request),"result_sha256":digest(&result),"elapsed_ns":ns,"progress_events":b.progress,
     "work":{"inspected":ev.get("inspected").or_else(||result.get("inspected")),"targets":result.get("targets"),"total_witnesses":ev["total"],"matched":ev["matched"],"admitted":ev["admitted"],"excluded":ev["excluded"],"page_offset":ev["offset"],"returned":ev["items"].as_array().map(Vec::len),"steps":run["steps"].as_array().map(Vec::len)},
     "matched":b.matched,"sampled_out":b.omitted,"truncated":b.dropped>0,"dropped":b.dropped,"event_bytes":b.bytes});
        if matches!(op, "model.train" | "model.append") {
            observation["work"]["milestones"] = Value::Array(std::mem::take(&mut b.fit));
        }
        observation["events"] = Value::Array(std::mem::take(&mut b.events));
        let mut reply = json!({});
        reply["result"] = result;
        reply["telemetry"] = observation;
        reply
    }
}
