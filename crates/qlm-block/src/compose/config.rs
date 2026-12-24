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

/// The refusal of a slot stage that does not declare its version budget: every slot write is a version, and the
/// engine supplies no default.
pub const MISSING_MAX_VERSIONS: &str =
    "a slot stage must declare max_versions (the live versions each slot keeps)";
/// The refusal of a declared version budget that is not a positive integer.
pub const NONPOSITIVE_MAX_VERSIONS: &str = "expected positive max_versions";

/// The refusal of a slot stage that does not declare its identity policy (C3): every slot key and value is a
/// mention whose referent the policy constructs, and the engine supplies no default.
pub const MISSING_IDENTITY: &str =
    "a slot stage must declare identity (how a mention's referent is constructed)";

use crate::cycle::construct::keys as identity_keys;
pub use crate::cycle::construct::IdentityPolicy;

/// The identity policy's JSON form: `{lexical, introduced, introduced_beside, max_candidates, max_assignments}`, weights as numbers or
/// decimal strings; every field required, the policy checked ([`IdentityPolicy::check`]).
pub fn identity_from_json(v: &Value) -> Result<IdentityPolicy, String> {
    let o = obj(v, identity_keys::IDENTITY)?;
    if let Some(k) = o.keys().find(|k| {
        ![
            identity_keys::LEXICAL,
            identity_keys::INTRODUCED,
            identity_keys::INTRODUCED_BESIDE,
            identity_keys::MAX_CANDIDATES,
            identity_keys::MAX_ASSIGNMENTS,
        ]
        .contains(&k.as_str())
    }) {
        return Err(format!("identity: unknown key {k:?}"));
    }
    let p = IdentityPolicy {
        lexical: f(o, identity_keys::LEXICAL)?,
        introduced: f(o, identity_keys::INTRODUCED)?,
        introduced_beside: f(o, identity_keys::INTRODUCED_BESIDE)?,
        max_candidates: usize::try_from(u(o, identity_keys::MAX_CANDIDATES)?)
            .map_err(|_| "identity: max_candidates too large".to_string())?,
        max_assignments: usize::try_from(u(o, identity_keys::MAX_ASSIGNMENTS)?)
            .map_err(|_| "identity: max_assignments too large".to_string())?,
    };
    p.check().map_err(|e| e.to_string())?;
    Ok(p)
}

/// The identity policy's JSON form (weights as decimal strings that read back exactly).
pub fn identity_to_json(p: &IdentityPolicy) -> Value {
    json!({identity_keys::LEXICAL: num(p.lexical), identity_keys::INTRODUCED: num(p.introduced),
        identity_keys::INTRODUCED_BESIDE: num(p.introduced_beside),
        identity_keys::MAX_CANDIDATES: p.max_candidates, identity_keys::MAX_ASSIGNMENTS: p.max_assignments})
}

/// Settings of the slot decision rules: token ids and flags, no word lists.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotRulesConfig {
    /// Maximum live versions per directed slot, including the current one (declared, positive: a slot stage that
    /// does not declare it is refused, [`MISSING_MAX_VERSIONS`]).
    pub max_versions: u32,
    /// How a mention's referent is constructed (declared: a slot stage without it is refused, [`MISSING_IDENTITY`]).
    pub identity: IdentityPolicy,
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
            StageConfig::Exact(_) => "exact_log_linear",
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

/// Refusals of the unknown token's declaration: it is named exactly when the open vocabulary is.
pub const UNK_WITHOUT_SPELL: &str =
    "an unknown token without an open vocabulary (spell): nothing spells it";
pub const UNK_WITHOUT_SPELL_MISSING: &str = "an open vocabulary (spell) without its unknown token";

/// The whole composition: base model → stages (in order) → open vocabulary (optional) → stages
/// above it (in order).
#[derive(Clone, Debug, PartialEq)]
pub struct ComposeConfig {
    /// The segment end token of the base vocabulary (END).
    pub end: u32,
    /// The base vocabulary's unknown token, which the open vocabulary spells: given exactly when `spell` is (a
    /// composition without an open vocabulary has no unknown token to name).
    pub unk: Option<u32>,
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
    match get(o, k)? {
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

/// Source declarations must be understood before model construction.
/// A caller can omit an optional field, but cannot add a computation
/// that would disappear when the configuration is written again.
pub(super) fn fields(o: &Map<String, Value>, what: &str, allowed: &[&str]) -> Result<(), String> {
    if let Some(key) = o.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(format!("{what}: unknown field {key:?}"));
    }
    Ok(())
}

impl ComposeConfig {
    /// The JSON form (floats as decimal strings that read back exactly).
    pub fn to_json(&self) -> Value {
        let stages: Vec<Value> = self
            .stages
            .iter()
            .map(|s| match s {
                StageConfig::Exact(c) => json!({"kind": s.kind(), "k_base": num(c.k_base),
                    "w": num(c.w), "floor": num(c.floor), "prefix": c.prefix}),
                StageConfig::Evidence(c) => json!({"kind": s.kind(), "g_new": num(c.g_new),
                    "g_old": num(c.g_old), "after_segments": c.after_segments}),
                StageConfig::Slots(c) => {
                    let mut stage = json!({"kind": s.kind(), "recency": num(c.recency),
                    "rho": num(c.rho), "carry": c.carry, "consume": c.consume,
                    "topic": c.rules.topic, "pronouns": c.rules.pronouns,
                    "label": c.rules.label, "question": c.rules.question});
                    stage["max_versions"] = json!(c.rules.max_versions);
                    stage[identity_keys::IDENTITY] = identity_to_json(&c.rules.identity);
                    stage
                }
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
        fields(
            o,
            "composition",
            &["version", "end", "unk", "stages", "spell", "top"],
        )?;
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
                "exact_log_linear" => {
                    fields(s, kind, &["kind", "k_base", "w", "floor", "prefix"])?;
                    StageConfig::Exact(ExactMixConfig {
                        k_base: f(s, "k_base")?,
                        w: f(s, "w")?,
                        floor: f(s, "floor")?,
                        prefix: ids(s, "prefix")?,
                    })
                }
                "mask_evidence" => {
                    fields(s, kind, &["kind", "g_new", "g_old", "after_segments"])?;
                    StageConfig::Evidence(MaskEvidenceConfig {
                        g_new: f(s, "g_new")?,
                        g_old: f(s, "g_old")?,
                        after_segments: u(s, "after_segments")? as usize,
                    })
                }
                "slots" => {
                    fields(
                        s,
                        kind,
                        &[
                            "kind",
                            "recency",
                            "rho",
                            "carry",
                            "consume",
                            "topic",
                            "pronouns",
                            "label",
                            "question",
                            "max_versions",
                            identity_keys::IDENTITY,
                        ],
                    )?;
                    StageConfig::Slots(SlotStageConfig {
                        recency: f(s, "recency")?,
                        rho: f(s, "rho")?,
                        carry: b(s, "carry")?,
                        consume: b(s, "consume")?,
                        rules: SlotRulesConfig {
                            max_versions: s
                                .get("max_versions")
                                .ok_or(MISSING_MAX_VERSIONS)?
                                .as_u64()
                                .and_then(|n| u32::try_from(n).ok())
                                .filter(|&n| n > 0)
                                .ok_or(NONPOSITIVE_MAX_VERSIONS)?,
                            identity: identity_from_json(
                                s.get(identity_keys::IDENTITY).ok_or(MISSING_IDENTITY)?,
                            )?,
                            topic: b(s, "topic")?,
                            pronouns: ids(s, "pronouns")?,
                            label: opt_id(s, "label")?,
                            question: opt_id(s, "question")?,
                        },
                    })
                }
                k => return Err(format!("unknown stage kind {k:?}")),
            });
        }
        let spell = match get(o, "spell")? {
            Value::Null => None,
            v => {
                let s = obj(v, "\"spell\"")?;
                fields(
                    s,
                    "spell",
                    &[
                        "symbols",
                        "fallback",
                        "lam",
                        "half",
                        "beta",
                        "max_len",
                        "max_words",
                    ],
                )?;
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
        let listed = match o.get("top") {
            None => &[][..],
            Some(Value::Array(top)) => top.as_slice(),
            Some(_) => return Err("top must be a list".into()),
        };
        for t in listed {
            match obj(t, "a top stage")?.get("kind").and_then(|k| k.as_str()) {
                Some("numeric_read") => {
                    top.push(TopStageConfig::Numeric(NumericReadConfig::from_json(t)?))
                }
                k => return Err(format!("unknown top stage kind {k:?}")),
            }
        }
        let cfg = ComposeConfig {
            end: id(get(o, "end")?, "end")?,
            unk: match o.get("unk") {
                None | Some(Value::Null) => None,
                Some(u) => Some(id(u, "unk")?),
            },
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
        match (self.unk, &self.spell) {
            (Some(u), Some(_)) if u == self.end => {
                return Err("the end and unknown tokens must differ".into())
            }
            (None, Some(_)) => return Err(UNK_WITHOUT_SPELL_MISSING.into()),
            (Some(_), None) => return Err(UNK_WITHOUT_SPELL.into()),
            _ => {}
        }
        if !self.top.is_empty() && self.spell.is_none() {
            return Err("stages above the open vocabulary need it".into());
        }
        for t in &self.top {
            match t {
                TopStageConfig::Numeric(c) => c.check()?,
            }
        }
        let mut kinds: Vec<&str> = self.stages.iter().map(|s| s.kind()).collect();
        kinds.extend(self.top.iter().map(|t| t.kind()));
        kinds.sort_unstable();
        if kinds.windows(2).any(|w| w[0] == w[1]) {
            return Err("at most one stage of each kind".into());
        }
        for s in &self.stages {
            match s {
                StageConfig::Exact(c) => {
                    if !(c.k_base.is_finite() && c.w.is_finite()) {
                        return Err("exact_log_linear: weights must be finite".into());
                    }
                    if !(c.floor > 0.0 && c.floor.is_finite()) {
                        return Err("exact_log_linear: floor must be finite and > 0".into());
                    }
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
