//! Declared evidence: its type, its supplied scale and its fitted weight, as every fitted read of this section states it.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One type of evidence with its supplied scale and its fitted weight: it adds `weight · value / scale`. A scale that
/// keeps the scaled value near one lets one ridge suit every weight.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weighted<T> {
    pub evidence: T,
    #[serde(with = "decimal")]
    pub scale: f64,
    #[serde(with = "decimal")]
    pub weight: f64,
}

/// What evidence calls one type of evidence, as in checkpoints and requests.
pub fn name(evidence: impl Serialize) -> String {
    let v = serde_json::to_value(evidence).expect("a unit variant serialises");
    v.as_str().unwrap_or_default().into()
}

/// The fitted log score, or log-odds, of these values.
pub(crate) fn total<T>(weights: &[Weighted<T>], values: &[f64]) -> f64 {
    let terms = weights.iter().zip(values);
    terms.map(|(w, v)| w.weight * v).sum()
}

/// The non-zero contributions by name.
pub(crate) fn terms<T: Copy + Serialize>(
    weights: &[Weighted<T>],
    values: &[f64],
) -> BTreeMap<String, f64> {
    let used = weights.iter().zip(values).filter(|(_, v)| **v != 0.0);
    used.map(|(w, v)| (name(w.evidence), w.weight * v))
        .collect()
}

/// No type twice, at least one, every scale positive and every weight a number.
pub(crate) fn declared<T: Copy + Ord>(weights: &[Weighted<T>]) -> bool {
    let distinct: BTreeSet<T> = weights.iter().map(|w| w.evidence).collect();
    !weights.is_empty()
        && distinct.len() == weights.len()
        && (weights.iter()).all(|w| w.weight.is_finite() && w.scale.is_finite() && w.scale > 0.0)
}

pub(crate) fn flag(b: bool) -> f64 {
    f64::from(u8::from(b))
}

/// Reals travel as their shortest exact decimal string.
pub(crate) mod decimal {
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        format!("{x:?}").serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        String::deserialize(d)?.parse().map_err(D::Error::custom)
    }
}
