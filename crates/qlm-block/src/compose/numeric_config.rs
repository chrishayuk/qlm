//! The JSON form of [`NumericReadConfig`] (values as exact text, floats as decimal strings).
//!
//! The derivations may offer acquired capabilities after the ALU operations: an optional
//! `"capabilities": [{"id": ID, "name": str, "domain": "non_negative_integers" | "any", "work": n,
//! "store_bits": n}, ...]` names them by content id, in enumeration order. The ids resolve against the
//! checkpoint's capability library (section `capabilities/1`, [`crate::ModelLibrary`]); an id the library
//! does not hold, and any id when there is no library, is refused. Without the field (every checkpoint
//! written before it) the derivations use the ALU only, as before; an empty list is written as no field.

use super::numeric::{NumericReadConfig, QuestionKey};
use super::question::QuestionSpan;
use crate::invoke::Invocable;
use crate::model_library::ModelLibrary;
use crate::quantity::{DeriveConfig, Domain, Expression, NumeralTokens};
use qlm_alu::{AluOp, Value};
use serde_json::{json, Map, Value as Json};

/// The keys a numeric_read configuration may have.
const NUMERIC_READ_KEYS: &[&str] = &[
    "kind",
    "ops",
    "depth",
    "beam",
    "max_abs",
    "bound_from",
    "result_bits",
    "work_bits",
    "said_max_abs",
    "said_max_places",
    "min_lam",
    "post_n",
    "sign",
    "prefixes",
    "group_sep",
    "group_len",
    "decimal_sep",
    "question_delimiters",
    "question_mark",
    "value_key",
    "bool_key",
    "end_word",
    "capabilities",
    "max_offered",
];

/// Keys a frozen checkpoint may carry that no longer configure anything: accepted (each checked to be well formed)
/// and ignored, a load-time translation. `bind_said_results` (E7): since T3 a mention that says a committed Result
/// is that Result whatever the key says.
const RETIRED_NUMERIC_READ_KEYS: &[&str] = &["bind_said_results"];

fn num(x: f64) -> Json {
    Json::String(format!("{x:?}"))
}
fn get<'a>(o: &'a Map<String, Json>, k: &str) -> Result<&'a Json, String> {
    o.get(k)
        .ok_or_else(|| format!("numeric_read: missing \"{k}\""))
}
fn f(o: &Map<String, Json>, k: &str) -> Result<f64, String> {
    match get(o, k)? {
        Json::String(s) => s
            .parse()
            .map_err(|_| format!("\"{k}\": {s:?} is not a number")),
        Json::Number(n) => n.as_f64().ok_or_else(|| format!("\"{k}\": not a number")),
        v => Err(format!("\"{k}\": {v} is not a number")),
    }
}
fn u(o: &Map<String, Json>, k: &str) -> Result<u64, String> {
    get(o, k)?
        .as_u64()
        .ok_or_else(|| format!("\"{k}\" must be a non-negative integer"))
}
fn s(o: &Map<String, Json>, k: &str) -> Result<String, String> {
    Ok(get(o, k)?
        .as_str()
        .ok_or_else(|| format!("\"{k}\" must be a string"))?
        .to_string())
}
fn strs(o: &Map<String, Json>, k: &str) -> Result<Vec<String>, String> {
    get(o, k)?
        .as_array()
        .ok_or_else(|| format!("\"{k}\" must be a list"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("\"{k}\": strings"))
        })
        .collect()
}
fn val(t: &str) -> Result<Value, String> {
    Value::parse_bounded(t, crate::execution_contracts::MAX_DIGITS)
        .map_err(|e| format!("value {t:?}: {e}"))
}
fn opt_char(o: &Map<String, Json>, k: &str) -> Result<Option<char>, String> {
    match get(o, k)? {
        Json::Null => Ok(None),
        Json::String(t) if t.chars().count() == 1 => Ok(t.chars().next()),
        v => Err(format!("\"{k}\": {v} is not one character")),
    }
}
fn key(o: &Map<String, Json>, k: &str) -> Result<QuestionKey, String> {
    let m = get(o, k)?.as_object().ok_or("a key layout object")?;
    Ok(QuestionKey {
        question_words: u(m, "question_words")? as usize,
        empty_as_none: get(m, "empty_as_none")?
            .as_bool()
            .ok_or("empty_as_none: true or false")?,
    })
}

fn capability_json(c: &Invocable) -> Json {
    json!({"id": c.id.to_string(), "name": c.name, "domain": c.domain.name(), "work": c.work,
           "store_bits": c.store_bits})
}

/// Resolution fails before writing a checkpoint if any graph reference is dangling.
#[derive(Debug, PartialEq, Eq)]
pub enum NumericConfigError {
    MissingCapability(qlm_program::capability::Id),
    NoLibrary,
    MissingDerivationPolicy,
    Invalid(String),
}

impl std::fmt::Display for NumericConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingCapability(id) => {
                write!(f, "capability {id} is not in the checkpoint's library")
            }
            Self::MissingDerivationPolicy => {
                f.write_str("the numeric read needs a derivation policy")
            }
            Self::NoLibrary => f.write_str(
                "numeric_read names capabilities, but the checkpoint has no capabilities section",
            ),
            Self::Invalid(reason) => f.write_str(reason),
        }
    }
}
impl std::error::Error for NumericConfigError {}
impl From<String> for NumericConfigError {
    fn from(reason: String) -> Self {
        Self::Invalid(reason)
    }
}
impl From<&str> for NumericConfigError {
    fn from(reason: &str) -> Self {
        Self::Invalid(reason.into())
    }
}

/// The capabilities `o` names (none without the field), resolved in `library`.
fn capabilities(
    o: &Map<String, Json>,
    library: Option<&ModelLibrary>,
) -> Result<Vec<Invocable>, NumericConfigError> {
    let Some(list) = o.get("capabilities") else {
        return Ok(Vec::new());
    };
    let list = list
        .as_array()
        .filter(|l| !l.is_empty())
        .ok_or("\"capabilities\" must be a non-empty list (no capabilities: no field)")?;
    let library = library.ok_or(NumericConfigError::NoLibrary)?;
    list.iter()
        .map(|c| {
            let c = c.as_object().ok_or("a capability is an object")?;
            if let Some(k) = (c.keys())
                .find(|k| !["id", "name", "domain", "work", "store_bits"].contains(&k.as_str()))
            {
                return Err(format!("a capability: unknown field {k:?}").into());
            }
            let id = s(c, "id")?
                .parse()
                .map_err(|e| format!("a capability id: {e:?}"))?;
            let domain = s(c, "domain")?;
            let domain = Domain::from_name(&domain)
                .ok_or_else(|| format!("unknown domain {domain:?} (non_negative_integers, any)"))?;
            if library.get(id).is_none() {
                return Err(NumericConfigError::MissingCapability(id));
            }
            library
                .invocable(
                    id,
                    &s(c, "name")?,
                    domain,
                    u(c, "work")?,
                    u(c, "store_bits")?,
                )
                .map_err(Into::into)
        })
        .collect()
}

impl NumericReadConfig {
    pub fn to_json(&self) -> Json {
        let d = &self.derive;
        let k = |q: &QuestionKey| json!({"question_words": q.question_words, "empty_as_none": q.empty_as_none});
        let mut v = json!({
            "kind": "numeric_read",
            "ops": d.ops.iter().map(|o| o.name()).collect::<Vec<_>>(),
            "depth": d.depth, "beam": d.beam,
            "max_abs": d.max_abs.as_ref().map(|v| v.to_string()), "bound_from": d.bound_from,
            "result_bits": self.result_bits, "work_bits": self.work_bits,
            "said_max_abs": self.expression.max_abs.to_string(),
            "said_max_places": self.expression.max_places,
            "min_lam": num(self.min_lam), "post_n": num(self.post_n), "sign": self.sign,
            "prefixes": self.tokens.prefixes,
            "group_sep": self.tokens.group_sep.map(String::from),
            "group_len": self.tokens.group_len,
            "decimal_sep": self.tokens.decimal_sep.map(String::from),
            "question_delimiters": self.question.delimiters, "question_mark": self.question.mark,
            "value_key": k(&self.value_key), "bool_key": k(&self.bool_key),
            "end_word": self.end_word,
        });
        if !d.capabilities.is_empty() {
            v["capabilities"] = d.capabilities.iter().map(capability_json).collect();
        }
        // written only when declared: a checkpoint without the key keeps its bytes
        if let Some(m) = self.max_offered {
            v["max_offered"] = json!(m);
        }
        v
    }

    /// The configuration of `v`, which names no capability (see [`NumericReadConfig::from_json_with`]).
    pub fn from_json(v: &Json) -> Result<Self, String> {
        Self::from_json_with(v, None).map_err(|e| e.to_string())
    }

    /// The configuration of `v`, its capabilities resolved in `library` (the checkpoint's).
    pub fn from_json_with(
        v: &Json,
        library: Option<&ModelLibrary>,
    ) -> Result<Self, NumericConfigError> {
        let o = v.as_object().ok_or("numeric_read must be an object")?;
        // an unknown key is refused: a field this engine does not know would otherwise be ignored silently
        // (every frozen package's keys are in this list; checked over the checkpoints on disk, 15 Dec)
        let known =
            |k: &str| NUMERIC_READ_KEYS.contains(&k) || RETIRED_NUMERIC_READ_KEYS.contains(&k);
        if let Some(k) = o.keys().find(|k| !known(k.as_str())) {
            return Err(format!("numeric_read: unknown field {k:?}").into());
        }
        for k in RETIRED_NUMERIC_READ_KEYS {
            if let Some(v) = o
                .get(*k)
                .filter(|v| !matches!(v, Json::Null | Json::Bool(_)))
            {
                return Err(format!("{k}: {v} is not a boolean").into());
            }
        }
        let ops = strs(o, "ops")?
            .iter()
            .map(|t| t.parse::<AluOp>().map_err(|e| format!("op {t:?}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let max_abs = match get(o, "max_abs")? {
            Json::Null => None,
            Json::String(t) => Some(val(t)?),
            v => return Err(format!("max_abs: {v}").into()),
        };
        let mut cfg = NumericReadConfig {
            derive: DeriveConfig {
                ops,
                depth: u(o, "depth")? as usize,
                beam: u(o, "beam")? as usize,
                max_abs,
                bound_from: u(o, "bound_from")? as usize,
                capabilities: capabilities(o, library)?,
                max_expansions: NUMERIC_READ_MAX_EXPANSIONS,
                // execution steps, set below from the operations offered (numeric_read_max_work)
                max_work: 0,
            },
            result_bits: u(o, "result_bits")?,
            work_bits: u(o, "work_bits")?,
            expression: Expression {
                max_abs: val(&s(o, "said_max_abs")?)?,
                max_places: u(o, "said_max_places")? as usize,
            },
            min_lam: f(o, "min_lam")?,
            post_n: f(o, "post_n")?,
            sign: s(o, "sign")?,
            tokens: NumeralTokens {
                prefixes: strs(o, "prefixes")?,
                group_sep: opt_char(o, "group_sep")?,
                group_len: u(o, "group_len")? as usize,
                decimal_sep: opt_char(o, "decimal_sep")?,
            },
            question: QuestionSpan {
                delimiters: strs(o, "question_delimiters")?,
                mark: s(o, "question_mark")?,
            },
            value_key: key(o, "value_key")?,
            bool_key: key(o, "bool_key")?,
            end_word: s(o, "end_word")?,
            max_offered: match o.get("max_offered") {
                None | Some(Json::Null) => None,
                Some(_) => Some(u(o, "max_offered")? as usize),
            },
        };
        cfg.derive.max_work = numeric_read_max_work(&cfg.derive)?;
        cfg.check()?;
        Ok(cfg)
    }

    pub fn check(&self) -> Result<(), String> {
        self.derive.check()?;
        self.expression.check()?;
        if !(self.min_lam >= 0.0 && self.min_lam.is_finite()) {
            return Err("numeric_read: min_lam must be finite and >= 0".into());
        }
        if !(self.post_n >= 0.0 && self.post_n.is_finite()) {
            return Err("numeric_read: post_n must be finite and >= 0".into());
        }
        if self.result_bits == 0 || self.work_bits == 0 {
            return Err("numeric_read: ALU limits must be > 0".into());
        }
        Ok(())
    }
}

impl PartialEq for NumericReadConfig {
    fn eq(&self, other: &Self) -> bool {
        self.to_json() == other.to_json()
    }
}

/// The numeric read's derivation search may attempt at most this many applications (refused ones included); the read
/// FAILS if it is reached, so it can never truncate a read silently. Stated, not fitted: the section format has no
/// field for it yet. The largest delivered search (depth 2, beam 20, 4 operations) attempts n(n-1)·4 applications at
/// depth 1 and at most 20·2(n+1)·4 at depth 2, about 18,000 for a frame of n = 50 records, so this leaves a margin
/// of about 50×. The derivation checks on the gate texts run every read under it (a bound that binds would fail
/// the read). Its work account is [`numeric_read_max_work`].
/// **Deletion condition:** the next numeric_read section format states `max_expansions` (with an identity
/// migration), and this constant is deleted in that commit.
pub const NUMERIC_READ_MAX_EXPANSIONS: u64 = 1_000_000;

/// The derivation search's work account, in program execution steps (the unit of `Invocable::work` and of the cycle's
/// work accounts): [`NUMERIC_READ_MAX_EXPANSIONS`] applications, each at most the largest step bound of the operations
/// offered. So the work account can never bind before the expansion account does. It is not the ALU's `work_bits`,
/// which bounds the size in bits of one operation's intermediate values, not a count of steps.
pub fn numeric_read_max_work(derive: &DeriveConfig) -> Result<u64, String> {
    let per = (crate::quantity::operations(derive)?.iter())
        .map(|c| c.work)
        .max()
        .unwrap_or(0);
    Ok(NUMERIC_READ_MAX_EXPANSIONS.saturating_mul(per))
}
