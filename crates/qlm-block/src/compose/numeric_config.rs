//! What a [`NumericReadConfig`] says as text (values exact, floats as decimal strings), its checks and its bounds. The
//! step's content id is over that text ([`NumericReadConfig::to_json`]); a saved model holds the same settings as typed
//! fields.

use super::numeric::{NumericReadConfig, QuestionKey};
use crate::invoke::Invocable;
use crate::quantity::DeriveConfig;
use serde_json::{json, Value as Json};

fn num(x: f64) -> Json {
    Json::String(format!("{x:?}"))
}
fn capability_json(c: &Invocable) -> Json {
    json!({"id": c.id.to_string(), "name": c.name, "domain": c.domain.name(), "work": c.work,
           "store_bits": c.store_bits})
}

/// Why a session of a composition is refused.
#[derive(Debug, PartialEq, Eq)]
pub enum NumericConfigError {
    MissingDerivationPolicy,
    Invalid(String),
}

impl std::fmt::Display for NumericConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingDerivationPolicy => {
                f.write_str("the numeric read needs a derivation policy")
            }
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
        // written only when declared
        if let Some(m) = self.max_offered {
            v["max_offered"] = json!(m);
        }
        v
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
