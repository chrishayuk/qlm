//! `qlm run CKPT [FILE]`: a checkpoint's whole model answering requests, from the checkpoint alone.
//!
//! Requests are read from FILE or standard input, one JSON object per line, and answered in order,
//! one line each; the first line printed says what is answering. Every request is a new document.
//!
//! ```text
//! request  {"prompt": "...",            text, encoded by the checkpoint's text layer, observed
//!           "max_tokens": 32,           how many ids to generate at most
//!           "ends": 1,                  stop after this many sentence ends (0: never)
//!           "close": false,             end the prompt's last sentence if it is open
//!           "sample": {"temperature": 0.7, "top": 20, "uniforms": [...]},
//!                                       one draw per number; without it, the most probable id
//!           "admission": {"story_read": {"observed": "all", "statistical": 1}, "memory": null},
//!           "derivations": false}       every derivation of every number read
//! header   {"checkpoint_id", "engine_revision", "label", "exposure": {section: ...}}
//! answer   {"prompt_ids", "ids", "text", "record", "reads": [{"value", "p", "expression", "printed",
//!           "most_probable", "gate", "records"?, "derivations"?, "graph"?}], "error"?}
//! ```
//! A read's `value` is the number printed, `p` its probability over all its derivations, and
//! `printed` the most probable of those, which `expression` shows. `most_probable` is the read's most
//! probable derivation whatever its value: it can give another number, so it explains no answer.
//! Both are indices into `derivations`.
//!
//! With `"derivations": true` a read also has `graph`: what it left in the document's working graph, read after
//! generation (nothing is computed). `goal` is the read's Goal node; `results` are the Result nodes it kept, each
//! with its index in `derivations`, its status and its `derived_from` edges (`kind` "quantity" or "result"; a
//! quantity's value, sentence and position as the node holds them); `said` are the Token nodes that said a value in
//! response to the Goal (`responds_to`), with the span length and the Results they express. Node ids are the
//! document graph's and stay valid for the whole request.
//!
//! `record` says what produced the answer (`ComposedSession::record`): nothing here comes from the
//! caller, so no part of it is untracked.
//!
//! A request that cannot be run is answered with its `error` and what was generated before it;
//! the program goes on, and ends with status 1.
//!
//! `--timings` adds wall-clock times measured inside the process, for comparing runners like for like:
//! the header gets `"timings": {"load_s"}` (open, verify and build everything), and each answer
//! `"timings": {"session_s", "prompt_s", "generate_s", "prompt_ids", "ids", "text_bytes",
//! "ids_per_s"}` (making the session; encoding and observing the prompt; generating; `ids_per_s` is
//! generated ids over `generate_s`). Times vary from run to run, so without the flag nothing printed
//! changes and the output stays comparable line for line.

use crate::fail;
use qlm_block::compose::{Composition, StepAllowance, Stop, ValueTrace};
use qlm_block::sample::Sampler;
use qlm_block::spell::TextLayer;
use qlm_block::{Model, Operand, Policy, Sections, StoryAdmission};
use qlm_format::Checkpoint;
use qlm_wgraph::Mode;
use serde_json::{json, Map, Value};
use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

struct Loaded {
    occurrences: Option<qlm_block::occurrence::Read>,
    model: Arc<Model>,
    composition: Composition,
    text: TextLayer,
    max_tokens: usize,
}

const KEYS: [&str; 9] = [
    "edits",
    "distribution",
    "prompt",
    "max_tokens",
    "ends",
    "close",
    "sample",
    "admission",
    "derivations",
];

pub fn main(args: &[String]) {
    let timings = args.iter().any(|a| a == "--timings");
    let at = args.iter().position(|a| a == "--max-tokens");
    let max_tokens = match at.map(|i| args.get(i + 1).and_then(|n| n.parse().ok())) {
        None => 4096,
        Some(Some(n)) => n,
        Some(None) => fail("--max-tokens takes a number"),
    };
    let files: Vec<&String> = (args.iter().enumerate())
        .filter(|(i, _)| at.is_none_or(|a| *i != a && *i != a + 1))
        .map(|(_, a)| a)
        .filter(|a| *a != "--timings")
        .collect();
    let (path, requests) = match files[..] {
        [c] if !c.starts_with("--") => (c, None),
        [c, f] if !c.starts_with("--") && !f.starts_with("--") => (c, Some(f)),
        _ => fail("qlm run CKPT [FILE] [--max-tokens N] [--timings]"),
    };
    let start = Instant::now();
    let (l, mut header) = load(path, max_tokens).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    if timings {
        header["timings"] = json!({"load_s": start.elapsed().as_secs_f64()});
    }
    let input: Box<dyn BufRead> = match requests {
        None => Box::new(std::io::stdin().lock()),
        Some(f) => match std::fs::File::open(f) {
            Ok(x) => Box::new(std::io::BufReader::new(x)),
            Err(e) => fail(&format!("{f}: {e}")),
        },
    };
    let mut out = std::io::stdout().lock();
    let mut put = |v: &Value| {
        if writeln!(out, "{v}").and_then(|_| out.flush()).is_err() {
            std::process::exit(1)
        }
    };
    put(&header);
    let mut failed = false;
    for line in input.lines() {
        let line = line.unwrap_or_else(|e| fail(&format!("the requests: {e}")));
        if line.trim().is_empty() {
            continue;
        }
        let answer = l
            .answer(&line, timings)
            .unwrap_or_else(|e| json!({"error": e}));
        failed |= answer.get("error").is_some();
        put(&answer);
    }
    if failed {
        std::process::exit(1)
    }
}

/// The whole model and what the checkpoint says of itself.
fn load(path: &str, max_tokens: usize) -> Result<(Loaded, Value), String> {
    let ck = Checkpoint::open(path).map_err(|e| e.to_string())?;
    let mut sections = Sections::from_checkpoint(&ck).map_err(|e| e.to_string())?;
    let text = TextLayer::for_sections(ck.vocab.clone(), &sections)?;
    // the model sections, read once with the others, build the model (the composition does not read them)
    let occurrences = sections.occurrences.clone();
    let model_sections = std::mem::take(&mut sections.model);
    let composition = Composition::from_sections(sections, &ck.vocab)?.of_checkpoint(&ck.id);
    let model =
        Model::from_checkpoint_base_only_with(&ck, model_sections).map_err(|e| e.to_string())?;
    let p = ck.provenance();
    let exposure: Map<String, Value> = (p["sections"].as_object().into_iter().flatten())
        .map(|(k, v)| (k.clone(), v["exposure"].clone()))
        .collect();
    let header = json!({
        "checkpoint_id": ck.id,
        "engine_revision": qlm_format::ENGINE_REVISION,
        "label": p["label"],
        "exposure": exposure,
    });
    let l = Loaded {
        occurrences,
        model: Arc::new(model),
        composition,
        text,
        max_tokens,
    };
    Ok((l, header))
}

/// A field of the request: absent, or of the right kind.
fn field<T>(
    r: &Map<String, Value>,
    k: &str,
    read: impl Fn(&Value) -> Option<T>,
) -> Result<Option<T>, String> {
    match r.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => read(v).map(Some).ok_or(format!("{k}: not {v}")),
    }
}

fn number(v: &Value) -> Option<usize> {
    v.as_u64().and_then(|n| usize::try_from(n).ok())
}

/// The sampler and its uniform numbers.
fn sampler(v: &Value) -> Option<(Sampler, Vec<f64>)> {
    let o = v.as_object()?;
    if o.keys()
        .any(|k| !["temperature", "top", "uniforms"].contains(&k.as_str()))
    {
        return None;
    }
    let s = Sampler {
        temperature: o.get("temperature").map_or(Some(1.0), Value::as_f64)?,
        top: match o.get("top") {
            None | Some(Value::Null) => None,
            Some(n) => Some(number(n)?),
        },
    };
    let u = o.get("uniforms")?.as_array()?.iter().map(Value::as_f64);
    Some((s, u.collect::<Option<_>>()?))
}

impl Loaded {
    fn answer(&self, line: &str, timings: bool) -> Result<Value, String> {
        let r: Value = serde_json::from_str(line).map_err(|e| format!("not a request: {e}"))?;
        let r = r.as_object().ok_or("a request is an object")?;
        if let Some(k) = r.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(format!("unknown field {k:?} ({})", KEYS.join(", ")));
        }
        let prompt = field(r, "prompt", |v| v.as_str().map(str::to_string))?.ok_or("no prompt")?;
        let n = field(r, "max_tokens", number)?.ok_or("no max_tokens")?;
        let ends = field(r, "ends", number)?.unwrap_or(1);
        let close = field(r, "close", Value::as_bool)?.unwrap_or(false);
        let derivations = field(r, "derivations", Value::as_bool)?.unwrap_or(false);
        let sample = field(r, "sample", sampler)?;
        let admission = (r.get("admission").filter(|a| !a.is_null()))
            .map(StoryAdmission::from_json)
            .transpose()?;

        // the command's step allowance is the standard one, named here: a document longer than it admits is
        // refused before anything is written (see StepAllowance)
        let t0 = Instant::now();
        let bound = self
            .occurrences
            .as_ref()
            .map(|read| read.bind_prefix(&self.model, &self.text, &prompt))
            .transpose()?
            .flatten()
            .map(|b| Loaded {
                occurrences: Some(b.read),
                model: Arc::new(b.model),
                composition: b.composition,
                text: b.text,
                max_tokens: self.max_tokens,
            });
        let runtime = bound.as_ref().unwrap_or(self);
        let mut s = (runtime.composition)
            .session(runtime.model.clone(), Policy::Threshold, runtime.max_tokens)?
            .with_allowance(
                runtime
                    .occurrences
                    .as_ref()
                    .map_or(StepAllowance::STANDARD, |read| read.allowance()),
            );
        if let Some(a) = admission {
            s = s.with_admission(a).map_err(|e| e.to_string())?;
        }
        let t1 = Instant::now();
        let end = runtime.text.end();
        let prompt_ids = if close {
            runtime.text.encode_document(&prompt)
        } else {
            runtime.text.encode(&prompt)
        }
        .map_err(|e| e.to_string())?;
        for &t in &prompt_ids {
            s.push_unscored_from(t, Mode::Observed)?;
        }
        // the reads reported are the answer's: a number of the prompt that a read of the prompt offered has its
        // trace in the session too (a document pushed without reading holds the same reads as one that was
        // read), but it was not printed
        let mut interventions = Vec::new();
        let distribution = if field(r, "distribution", Value::as_bool)?.unwrap_or(false) {
            use qlm_block::compose::edit_request::GraphEditRequest as Request;
            let mut observe = |edit: Option<Request>| -> Result<Value, String> {
                if let Some(request) = edit {
                    s.apply_graph_edit(request).map_err(|e| e.to_string())?;
                }
                let (lp, evidence) = s.next_with_evidence().map_err(|e| format!("{e:?}"))?;
                let mut row = json!({"log_probs":lp,"evidence":evidence.to_json()});
                if let Some(read) = &runtime.occurrences {
                    if let Some(diff) = s.replay_difference().map_err(|e| format!("{e:?}"))? {
                        return Err(format!("replay difference {diff:?}"));
                    }
                    row["vocab"] = json!(runtime.text.vocab());
                    row["links"] = json!(read.links(&s.document().graph())?);
                    row["replay_equal"] = json!(true);
                }
                Ok(row)
            };
            let first = observe(None)?;
            if let Some(v) = r.get("edits") {
                use qlm_block::compose::edit_request::GraphEditRequest as E;
                let batch = v.as_array().ok_or("invalid edits")?;
                if runtime.occurrences.is_none() || batch.len() > 64 {
                    return Err("unsupported edits or budget".into());
                }
                for action in batch {
                    let obj = action
                        .as_object()
                        .filter(|o| o.len() == 2)
                        .ok_or("invalid edit")?;
                    let get = |k: &str| obj.get(k).and_then(number).ok_or("invalid edit");
                    let request = if obj.contains_key("from") {
                        E::ControlEdge {
                            from: get("from")?,
                            to: get("to")?,
                        }
                    } else {
                        E::OccurrenceLinks {
                            distance: get("distance")?,
                            changes: serde_json::from_value(
                                obj.get("changes").ok_or("missing changes")?.clone(),
                            )
                            .map_err(|e| e.to_string())?,
                        }
                    };
                    interventions.push(observe(Some(request))?);
                }
            }
            Some(first)
        } else if r.contains_key("edits") {
            return Err("edits require distribution".into());
        } else {
            None
        };
        let answer_from = s.words().len();
        let t2 = Instant::now();
        let stop = Stop {
            max_tokens: n,
            end: (ends > 0).then_some((end, ends)),
        };
        let (ids, ended) = match &sample {
            None => s.generate_greedy(stop),
            Some((sampler, u)) => s.generate_sampled(stop, *sampler, u),
        };
        let t3 = Instant::now();
        let doc = s.document().graph();
        let reads: Vec<Value> = (s.traces().iter())
            .filter(|t| t.position >= answer_from)
            .map(|t| {
                let mut v = read(t, derivations);
                if derivations {
                    v["graph"] = t.graph_account(&doc);
                }
                v
            })
            .collect();
        drop(doc);
        let n_prompt = prompt_ids.len();
        let mut out = json!({
            "prompt_ids": prompt_ids,
            "text": runtime.text.decode(&ids)?,
            "ids": ids,
            "record": s.record(),
            "reads": reads,
        });
        if !interventions.is_empty() {
            out["interventions"] = json!(interventions);
        }
        if let Some(d) = distribution {
            out["distribution"] = d;
        }
        if let Err(e) = ended {
            out["error"] = e.into();
        }
        if timings {
            let secs = |a: Instant, b: Instant| (b - a).as_secs_f64();
            let generate_s = secs(t2, t3);
            let n_ids = out["ids"].as_array().map_or(0, Vec::len);
            out["timings"] = json!({
                "session_s": secs(t0, t1),
                "prompt_s": secs(t1, t2),
                "generate_s": generate_s,
                "prompt_ids": n_prompt,
                "ids": n_ids,
                "text_bytes": out["text"].as_str().map_or(0, str::len),
                "ids_per_s": if generate_s > 0.0 { n_ids as f64 / generate_s } else { 0.0 },
            });
        }
        Ok(out)
    }
}

/// The account of one number the model gave.
fn read(t: &ValueTrace, all: bool) -> Value {
    let d = &t.read.derivations;
    let mut v = json!({
        "value": t.value,
        "gate": t.lam,
        "p": t.p_value(),
        "expression": t.top().map(|n| n.expression()),
        "printed": t.emitted(),
        "most_probable": t.most_probable(),
    });
    if all {
        let records = t.read.state.records.iter().map(|x| {
            json!({"value": x.value.to_string(), "sentence": x.sentence, "position": x.position,
                   "word": x.word})
        });
        v["records"] = records.collect();
        let items = d.items.iter().zip(&d.probs).map(|(x, p)| {
            let operands: Vec<Value> = (x.operands.iter())
                .map(|o| match o {
                    Operand::Record(i) => json!(["record", i]),
                    Operand::Derived(i) => json!(["derivation", i]),
                })
                .collect();
            json!({"op": x.op.as_ref().map(|o| o.name()), "operands": operands,
                   "value": x.value.to_string(), "p": p})
        });
        v["derivations"] = items.collect();
    }
    v
}
