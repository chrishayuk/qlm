//! The checkpoint runner shared by CLI, local RPC and HTTP.
//!
//! A consumer with this crate alone can acquire a model, answer requests against it before it is saved
//! ([`acquisition::before_save`]), save it ([`acquisition::save`]), open it cold ([`load`]) and answer the same
//! requests through the same [`Loaded::answer`]: a saved and an unsaved checkpoint go through
//! [`Loaded::from_checkpoint`] alike.
pub mod acquisition;
pub mod rpc;
/// Fitting a base model from prepared text, stage by stage.
pub use qlm_block::fit::base;
/// Fitting the clause read over a saved checkpoint (an experiment).
pub use qlm_block::fit::clauses;
/// Fitting the count-and-recency read over a saved checkpoint.
pub use qlm_block::fit::reuse;
pub use qlm_block::fit::selected;
pub use qlm_format::Checkpoint;
pub use rpc::{Engine, Refusal, VERSION};
/// Greedy continuation of one literal prompt. The checkpoint owns text encoding.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Generate {
    pub prompt: String,
    pub max_tokens: usize,
}
pub type Session = qlm_block::compose::ComposedSession<std::sync::Arc<qlm_block::Model>>;
use qlm_block::compose::{Composition, Stop, ValueTrace};
use qlm_block::sample::Sampler;
use qlm_block::spell::TextLayer;
use qlm_block::state::Mode;
use qlm_block::{Model, Operand, Policy, Sections, StoryAdmission};
use serde_json::{json, Map, Value};

use std::sync::Arc;
use std::time::Instant;

pub struct Loaded {
    occurrences: Option<qlm_block::occurrence::Form>,
    clauses: Option<qlm_block::clause_read::ClauseRead>,
    model: Arc<Model>,
    composition: Composition,
    text: TextLayer,
    max_tokens: usize,
}

pub const MAX_EDITS: usize = 64;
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

/// The whole model and what the checkpoint says of itself: the checkpoint at `path`, opened and verified, then
/// [`Loaded::from_checkpoint`].
pub fn load(path: &str, max_tokens: usize) -> Result<(Loaded, Value), Refusal> {
    let ck = Checkpoint::open(path).map_err(|e| e.to_string())?;
    Loaded::from_checkpoint(&ck, max_tokens)
}

/// The sha256 of the running program: the engine hash a checkpoint written by this program records. Read from the
/// executable itself, so no caller supplies it.
pub fn engine_digest() -> Result<String, String> {
    let program = std::env::current_exe().and_then(std::fs::read);
    program
        .map(|bytes| qlm_format::sha256_hex(&bytes))
        .map_err(|e| e.to_string())
}

impl Loaded {
    /// The whole model of a checkpoint, written or not, and what it says of itself (its id, this engine's revision,
    /// its label and each section's exposure). The one route from a checkpoint to a model that answers.
    pub fn from_checkpoint(ck: &Checkpoint, max_tokens: usize) -> Result<(Loaded, Value), Refusal> {
        let mut sections = Sections::from_checkpoint(ck).map_err(|e| e.to_string())?;
        let text = TextLayer::for_sections(ck.vocab.clone(), &sections)?;
        // the model sections, read once with the others, build the model (the composition does not read them)
        let occurrences = sections.occurrences.clone();
        let clauses = sections.clauses.clone();
        let model_sections = std::mem::take(&mut sections.model);
        let composition = Composition::from_sections(sections, &ck.vocab)?.of_checkpoint(&ck.id);
        let model =
            Model::from_checkpoint_base_only_with(ck, model_sections).map_err(|e| e.to_string())?;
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
        let max_tokens = composition
            .graph_call_limit()
            .map_or(max_tokens, |n| max_tokens.min(n));
        let l = Loaded {
            occurrences,
            clauses,
            model: Arc::new(model),
            composition,
            text,
            max_tokens,
        };
        Ok((l, header))
    }
}

/// A field of the request: absent, or of the right kind.
fn field<T>(
    r: &Map<String, Value>,
    k: &str,
    read: impl Fn(&Value) -> Option<T>,
) -> Result<Option<T>, Refusal> {
    match r.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => read(v)
            .map(Some)
            .ok_or_else(|| Refusal::Invalid(format!("{k}: not {v}"))),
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
    pub fn answer(&self, line: &str, timings: bool) -> Result<Value, Refusal> {
        let r: Value = serde_json::from_str(line)
            .map_err(|e| Refusal::Invalid(format!("not a request: {e}")))?;
        self.run_document(&r, timings).map(|(out, _, _)| out)
    }
    fn run_document(&self, r: &Value, timings: bool) -> Result<(Value, Session, u32), Refusal> {
        let r = r.as_object().ok_or("a request is an object")?;
        if let Some(k) = r.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(Refusal::Invalid(format!(
                "unknown field {k:?} ({})",
                KEYS.join(", ")
            )));
        }
        let prompt = field(r, "prompt", |v| v.as_str().map(str::to_string))?.ok_or("no prompt")?;
        let n = field(r, "max_tokens", number)?.ok_or("no max_tokens")?;
        let ends = field(r, "ends", number)?.unwrap_or(1);
        let close = field(r, "close", Value::as_bool)?.unwrap_or(false);
        let derivations = field(r, "derivations", Value::as_bool)?.unwrap_or(false);
        let sample = field(r, "sample", sampler)?;
        let settings = json!({"max_tokens":n,"close":close,"ends":ends,"derivations":derivations,
            "sample":sample.as_ref().map(|(s,_)|json!({"temperature":s.temperature,"top":s.top}))});
        let admission = (r.get("admission").filter(|a| !a.is_null()))
            .map(StoryAdmission::from_json)
            .transpose()
            .map_err(Refusal::Invalid)?;

        // the session's step allowance is the one its graph reads need (compose::steps::needed): a document longer
        // than its token budget is refused before anything is written
        let t0 = Instant::now();
        let bound = self
            .occurrences
            .as_ref()
            .map(|read| read.bind_prefix(&self.model, &self.text, &prompt))
            .transpose()?
            .flatten()
            .map(|b| Loaded {
                occurrences: Some(b.read),
                clauses: None,
                model: Arc::new(b.model),
                composition: b.composition,
                text: b.text,
                max_tokens: self.max_tokens,
            });
        let runtime = bound.as_ref().unwrap_or(self);
        let mut s = (runtime.composition).session(
            runtime.model.clone(),
            Policy::Threshold,
            runtime.max_tokens,
        )?;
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
            let mut observe = |edit: Option<Request>| -> Result<Value, Refusal> {
                if let Some(request) = edit {
                    s.apply_graph_edit(request).map_err(|e| e.to_string())?;
                }
                let (lp, evidence) = s.next_with_evidence().map_err(|e| format!("{e:?}"))?;
                let mut row = json!({"log_probs":lp,"evidence":evidence.to_json()});
                let graph_reads = (&runtime.occurrences, &runtime.clauses);
                if !matches!(graph_reads, (None, None)) {
                    if let Some(diff) = s.replay_difference().map_err(|e| format!("{e:?}"))? {
                        return Err(Refusal::Engine(format!("replay difference {diff:?}")));
                    }
                    row["vocab"] = json!(runtime.text.vocab());
                    let g = s.document().graph();
                    let links = graph_reads.0.as_ref().map(|read| read.links(&g));
                    row["links"] = json!(links.transpose()?.unwrap_or_default());
                    let identities = match graph_reads {
                        (Some(read), _) => read.identities(&g)?,
                        (None, Some(read)) => read.identities(&g)?,
                        (None, None) => vec![],
                    };
                    row["identity_links"] = (identities.into_iter())
                        .map(|(token, form, attached)| json!({"token": token, "form": form, "attached": attached}))
                        .collect();
                    row["replay_equal"] = json!(true);
                }
                Ok(row)
            };
            let first = observe(None)?;
            if let Some(v) = r.get("edits") {
                use qlm_block::compose::edit_request::GraphEditRequest as E;
                let batch = v.as_array().ok_or("invalid edits")?;
                let editable = runtime.occurrences.is_some() || runtime.clauses.is_some();
                if !editable || batch.len() > MAX_EDITS {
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
                    } else if obj.contains_key("attached") {
                        E::FormLink {
                            token: get("token")?,
                            attached: field(obj, "attached", Value::as_bool)?
                                .ok_or("invalid edit")?,
                        }
                    } else {
                        E::OccurrenceLinks {
                            distance: get("distance")?,
                            changes: serde_json::from_value(
                                obj.get("changes").ok_or("missing changes")?.clone(),
                            )
                            .map_err(|e| Refusal::Invalid(e.to_string()))?,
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
        let answer_from = s.words().map_err(Refusal::Invalid)?.len();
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
            "settings": settings,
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
        Ok((out, s, end))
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
