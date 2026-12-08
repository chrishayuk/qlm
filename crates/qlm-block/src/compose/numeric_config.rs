//! The JSON form of [`NumericReadConfig`] (values as exact text, floats as decimal strings).

use super::numeric::{NumericReadConfig, QuestionKey};
use super::top::QuestionSpan;
use crate::quantity::{DeriveConfig, Expression, NumeralTokens};
use qlm_alu::{AluOp, Value};
use serde_json::{json, Map, Value as Json};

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
    Value::parse_bounded(t, 4096).map_err(|e| format!("value {t:?}: {e}"))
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

impl NumericReadConfig {
    pub fn to_json(&self) -> Json {
        let d = &self.derive;
        let k = |q: &QuestionKey| json!({"question_words": q.question_words, "empty_as_none": q.empty_as_none});
        json!({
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
        })
    }

    pub fn from_json(v: &Json) -> Result<Self, String> {
        let o = v.as_object().ok_or("numeric_read must be an object")?;
        let ops = strs(o, "ops")?
            .iter()
            .map(|t| t.parse::<AluOp>().map_err(|e| format!("op {t:?}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let max_abs = match get(o, "max_abs")? {
            Json::Null => None,
            Json::String(t) => Some(val(t)?),
            v => return Err(format!("max_abs: {v}")),
        };
        let cfg = NumericReadConfig {
            derive: DeriveConfig {
                ops,
                depth: u(o, "depth")? as usize,
                beam: u(o, "beam")? as usize,
                max_abs,
                bound_from: u(o, "bound_from")? as usize,
                capabilities: Vec::new(),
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
        };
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
