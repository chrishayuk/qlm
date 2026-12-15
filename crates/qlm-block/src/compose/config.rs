//! The composition's configuration: which stages, in which order, with which coefficients and
//! rule settings. A plain struct with a JSON form (floats as decimal strings, as the story
//! section stores its coefficients), so a checkpoint layer can store it beside the stages' data.
//!
//! The configuration holds no tables and no masks: those are data ([`super::ComposeData`]).

use super::numeric::NumericReadConfig;
use crate::spell::SpellParams;
use serde_json::{json, Map, Value};

/// The JSON form's version.
pub const VERSION: u64 = 1;

/// The exact-context memory's mixture ([`crate::exact::ExactMixStep`]).
pub use crate::exact::ExactMixConfig;
use crate::mix::{ExactMix, Gate, GateFeature};

/// The mask evidence term ([`super::MaskEvidence`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MaskEvidenceConfig {
    /// Evidence for a masked token not yet seen in the document.
    pub g_new: f64,
    /// Evidence for a masked token already seen in the document.
    pub g_old: f64,
    /// The term acts once this many segments (end tokens) have completed.
    pub after_segments: usize,
}

/// The slot memory's read parameters and the decision rules' settings ([`super::SlotRules`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SlotStageConfig {
    pub recency: f64,
    pub rho: f64,
    pub carry: bool,
    pub consume: bool,
    pub rules: SlotRulesConfig,
}

/// Settings of the slot decision rules: token ids and flags, no word lists.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotRulesConfig {
    /// A span's subject may be the first token after its last label (a topic).
    pub topic: bool,
    /// Tokens that stand for the most recent subject.
    pub pronouns: Vec<u32>,
    /// The token that follows a label ("label :"); the label token itself is never a key.
    pub label: Option<u32>,
    /// The token that marks a span as a question (it writes nothing and sets the condition).
    pub question: Option<u32>,
}

/// One stage below the open vocabulary, in stack order.
#[derive(Clone, Debug, PartialEq)]
pub enum StageConfig {
    Exact(ExactMixConfig),
    Evidence(MaskEvidenceConfig),
    Slots(SlotStageConfig),
}

impl StageConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            StageConfig::Exact(c) => c.kind(),
            StageConfig::Evidence(_) => "mask_evidence",
            StageConfig::Slots(_) => "slots",
        }
    }
}

/// The open vocabulary on top of the stack: the alphabet and the spelling read's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SpellStageConfig {
    pub symbols: Vec<char>,
    pub fallback: usize,
    pub params: SpellParams,
    /// The most spelled words a document may remember (`None`: bounded by the session's ids only).
    pub max_words: Option<usize>,
}

/// One stage above the open vocabulary, in stack order.
#[derive(Clone, Debug, PartialEq)]
pub enum TopStageConfig {
    Numeric(NumericReadConfig),
}

impl TopStageConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            TopStageConfig::Numeric(_) => "numeric_read",
        }
    }
}

/// The whole composition: base model → stages (in order) → open vocabulary (optional) → stages
/// above it (in order).
#[derive(Clone, Debug, PartialEq)]
pub struct ComposeConfig {
    /// The segment end token of the base vocabulary (END).
    pub end: u32,
    /// The base vocabulary's unknown token (the open vocabulary spells what it stands for).
    pub unk: u32,
    pub stages: Vec<StageConfig>,
    pub spell: Option<SpellStageConfig>,
    /// Stages above the open vocabulary (they need it).
    pub top: Vec<TopStageConfig>,
}

fn num(x: f64) -> Value {
    Value::String(format!("{x:?}"))
}

fn get<'a>(o: &'a Map<String, Value>, k: &str) -> Result<&'a Value, String> {
    o.get(k).ok_or_else(|| format!("missing \"{k}\""))
}

fn f(o: &Map<String, Value>, k: &str) -> Result<f64, String> {
    num_of(get(o, k)?, k)
}

/// A number given as a decimal string or a JSON number.
fn num_of(v: &Value, k: &str) -> Result<f64, String> {
    match v {
        Value::String(s) => s
            .parse()
            .map_err(|_| format!("\"{k}\": {s:?} is not a number")),
        Value::Number(n) => n.as_f64().ok_or_else(|| format!("\"{k}\": not a number")),
        v => Err(format!("\"{k}\": {v} is not a number")),
    }
}

fn u(o: &Map<String, Value>, k: &str) -> Result<u64, String> {
    get(o, k)?
        .as_u64()
        .ok_or_else(|| format!("\"{k}\" must be a non-negative integer"))
}

fn id(v: &Value, k: &str) -> Result<u32, String> {
    v.as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| format!("\"{k}\": {v} is not a token id"))
}

fn ids(o: &Map<String, Value>, k: &str) -> Result<Vec<u32>, String> {
    get(o, k)?
        .as_array()
        .ok_or_else(|| format!("\"{k}\" must be a list"))?
        .iter()
        .map(|v| id(v, k))
        .collect()
}

fn opt_id(o: &Map<String, Value>, k: &str) -> Result<Option<u32>, String> {
    match get(o, k)? {
        Value::Null => Ok(None),
        v => id(v, k).map(Some),
    }
}

fn b(o: &Map<String, Value>, k: &str) -> Result<bool, String> {
    get(o, k)?
        .as_bool()
        .ok_or_else(|| format!("\"{k}\" must be true or false"))
}

fn obj<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    v.as_object()
        .ok_or_else(|| format!("{what} must be an object"))
}

impl ComposeConfig {
    /// The JSON form (floats as decimal strings that read back exactly).
    pub fn to_json(&self) -> Value {
        let stages: Vec<Value> = self
            .stages
            .iter()
            .map(|s| match s {
                StageConfig::Exact(c) => match &c.mix {
                    ExactMix::LogLinear { k_base, w, floor } => json!({"kind": s.kind(),
                        "k_base": num(*k_base), "w": num(*w), "floor": num(*floor), "prefix": c.prefix}),
                    ExactMix::Linear { floor, gate, features } => json!({"kind": s.kind(),
                        "floor": num(*floor), "bias": num(gate.bias),
                        "coef": gate.coef.iter().map(|&x| num(x)).collect::<Vec<_>>(),
                        "features": features.iter().map(GateFeature::name).collect::<Vec<_>>(),
                        "prefix": c.prefix}),
                },
                StageConfig::Evidence(c) => json!({"kind": s.kind(), "g_new": num(c.g_new),
                    "g_old": num(c.g_old), "after_segments": c.after_segments}),
                StageConfig::Slots(c) => json!({"kind": s.kind(), "recency": num(c.recency),
                    "rho": num(c.rho), "carry": c.carry, "consume": c.consume,
                    "topic": c.rules.topic, "pronouns": c.rules.pronouns,
                    "label": c.rules.label, "question": c.rules.question}),
            })
            .collect();
        let spell = self.spell.as_ref().map(|s| {
            let mut v = json!({"symbols": s.symbols.iter().collect::<String>(), "fallback": s.fallback,
                "lam": num(s.params.lam), "half": num(s.params.half),
                "beta": num(s.params.beta), "max_len": s.params.max_len});
            if let Some(n) = s.max_words {
                v["max_words"] = json!(n);
            }
            v
        });
        let top: Vec<Value> = self
            .top
            .iter()
            .map(|t| match t {
                TopStageConfig::Numeric(c) => c.to_json(),
            })
            .collect();
        json!({"version": VERSION, "end": self.end, "unk": self.unk, "stages": stages,
            "spell": spell, "top": top})
    }

    /// Read the JSON form (floats as decimal strings or numbers).
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let o = obj(v, "the configuration")?;
        let version = u(o, "version")?;
        if version != VERSION {
            return Err(format!(
                "configuration version {version}, expected {VERSION}"
            ));
        }
        let mut stages = Vec::new();
        for s in get(o, "stages")?
            .as_array()
            .ok_or("\"stages\" must be a list")?
        {
            let s = obj(s, "a stage")?;
            let kind = get(s, "kind")?
                .as_str()
                .ok_or("\"kind\" must be a string")?;
            stages.push(match kind {
                "exact_log_linear" => StageConfig::Exact(ExactMixConfig::log_linear(
                    f(s, "k_base")?,
                    f(s, "w")?,
                    f(s, "floor")?,
                    ids(s, "prefix")?,
                )),
                "exact_linear" => {
                    let list = |k: &str| {
                        get(s, k)?
                            .as_array()
                            .ok_or(format!("exact_linear: \"{k}\" must be a list"))
                    };
                    let coef = (list("coef")?.iter())
                        .map(|x| num_of(x, "coef"))
                        .collect::<Result<Vec<_>, String>>()?;
                    let features = (list("features")?.iter())
                        .map(|x| {
                            GateFeature::parse(
                                x.as_str().ok_or("exact_linear: a feature must be a name")?,
                            )
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    StageConfig::Exact(ExactMixConfig {
                        mix: ExactMix::Linear {
                            floor: f(s, "floor")?,
                            gate: Gate {
                                bias: f(s, "bias")?,
                                coef,
                            },
                            features,
                        },
                        prefix: ids(s, "prefix")?,
                    })
                }
                "mask_evidence" => StageConfig::Evidence(MaskEvidenceConfig {
                    g_new: f(s, "g_new")?,
                    g_old: f(s, "g_old")?,
                    after_segments: u(s, "after_segments")? as usize,
                }),
                "slots" => StageConfig::Slots(SlotStageConfig {
                    recency: f(s, "recency")?,
                    rho: f(s, "rho")?,
                    carry: b(s, "carry")?,
                    consume: b(s, "consume")?,
                    rules: SlotRulesConfig {
                        topic: b(s, "topic")?,
                        pronouns: ids(s, "pronouns")?,
                        label: opt_id(s, "label")?,
                        question: opt_id(s, "question")?,
                    },
                }),
                k => return Err(format!("unknown stage kind {k:?}")),
            });
        }
        let spell = match get(o, "spell")? {
            Value::Null => None,
            v => {
                let s = obj(v, "\"spell\"")?;
                Some(SpellStageConfig {
                    symbols: get(s, "symbols")?
                        .as_str()
                        .ok_or("\"symbols\" must be a string")?
                        .chars()
                        .collect(),
                    fallback: u(s, "fallback")? as usize,
                    params: SpellParams {
                        lam: f(s, "lam")?,
                        half: f(s, "half")?,
                        beta: f(s, "beta")?,
                        max_len: u(s, "max_len")? as usize,
                    },
                    max_words: match s.get("max_words") {
                        None | Some(Value::Null) => None,
                        Some(_) => Some(u(s, "max_words")? as usize),
                    },
                })
            }
        };
        let mut top = Vec::new();
        for t in o
            .get("top")
            .and_then(|t| t.as_array())
            .into_iter()
            .flatten()
        {
            match obj(t, "a top stage")?.get("kind").and_then(|k| k.as_str()) {
                Some("numeric_read") => {
                    top.push(TopStageConfig::Numeric(NumericReadConfig::from_json(t)?))
                }
                k => return Err(format!("unknown top stage kind {k:?}")),
            }
        }
        let cfg = ComposeConfig {
            end: id(get(o, "end")?, "end")?,
            unk: id(get(o, "unk")?, "unk")?,
            stages,
            spell,
            top,
        };
        cfg.check()?;
        Ok(cfg)
    }

    /// Validity of the settings on their own (the data are checked against them by
    /// [`super::Composition::new`]).
    pub fn check(&self) -> Result<(), String> {
        if self.end == self.unk {
            return Err("the end and unknown tokens must differ".into());
        }
        if !self.top.is_empty() && self.spell.is_none() {
            return Err("stages above the open vocabulary need it".into());
        }
        for t in &self.top {
            match t {
                TopStageConfig::Numeric(c) => c.check()?,
            }
        }
        // one exact memory: its stage is log-linear or linear
        let exact_kind = |s: &StageConfig| match s {
            StageConfig::Exact(_) => "exact memory",
            s => s.kind(),
        };
        let mut kinds: Vec<&str> = self.stages.iter().map(exact_kind).collect();
        kinds.extend(self.top.iter().map(|t| t.kind()));
        kinds.sort_unstable();
        if kinds.windows(2).any(|w| w[0] == w[1]) {
            return Err("at most one stage of each kind".into());
        }
        for s in &self.stages {
            match s {
                StageConfig::Exact(c) => {
                    c.mix.check().map_err(|e| format!("{}: {e}", c.kind()))?;
                }
                StageConfig::Evidence(c) => {
                    if !(c.g_new.is_finite() && c.g_old.is_finite()) {
                        return Err("mask_evidence: coefficients must be finite".into());
                    }
                }
                StageConfig::Slots(c) => {
                    if c.rules.label.is_some() && c.rules.label == c.rules.question {
                        return Err("slots: the label and question tokens must differ".into());
                    }
                }
            }
        }
        Ok(())
    }
}
