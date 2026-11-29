//! **Attention configuration**: the four stages of a position's read, kept independent.
//!
//! ```text
//!   address    relevance scores for the candidates (crate::address)
//!   candidates which nodes can be read: earlier words, optionally the current node (self) and
//!              START, optionally limited to a window
//!   select     which candidates are kept: all, positively scored only, top k, positive top k
//!   weight     how kept scores become read weights: damped s/(Σs+1), unit-sum s/Σs,
//!              softmax exp(s/temp)/Z, or uniform 1/n
//! ```
//!
//! These were one bundled rule in the fitted model (positive top-4, damped). Separating them
//! is what let QLM-ATTENTION-GAP-001 find that the damping and the positivity filter cost about
//! 0.12 bits at 10k, and that uniform weighting over every earlier word matches the best softmax.
//!
//! A checkpoint without an `attention` section keeps the original rule bit for bit
//! ([`AttentionConfig::legacy`]). Floats in the checkpoint are stored as strings: checkpoint ids
//! hash canonical JSON with no floats.

use crate::address::top_k;
use crate::route::{Route, Slot};
use serde_json::{json, Value};

/// Which nodes are read candidates, beyond the earlier words.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Candidates {
    /// The current node itself, at distance 0.
    pub self_node: bool,
    /// START, as a node before word 0 (distance t). Not a candidate at position 0.
    pub start: bool,
    /// Only the earlier words within this many positions of the current node.
    pub window: Option<usize>,
}

/// Which scored candidates are kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Selection {
    All,
    Positive,
    TopK(usize),
    PositiveTopK(usize),
}

/// How kept scores become read weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weighting {
    /// s / (Σ s + 1): the fitted rule (total mass < 1). Needs positive selection.
    Damped,
    /// s / Σ s (unit mass). Needs positive selection.
    UnitSum,
    /// exp((s - max) / temp) / Z (unit mass).
    Softmax { temp: f64 },
    /// 1 / n over the kept candidates (unit mass; the limit temp -> infinity).
    Uniform,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionConfig {
    pub candidates: Candidates,
    pub selection: Selection,
    pub weighting: Weighting,
}

impl AttentionConfig {
    /// The fitted model's rule: positive top `top`, damped, earlier words only.
    pub fn legacy(top: usize) -> Self {
        AttentionConfig {
            candidates: Candidates::default(),
            selection: Selection::PositiveTopK(top),
            weighting: Weighting::Damped,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let positive = matches!(
            self.selection,
            Selection::Positive | Selection::PositiveTopK(_)
        );
        if matches!(self.weighting, Weighting::Damped | Weighting::UnitSum) && !positive {
            return Err("damped and unit-sum weighting need positive selection (weights must be non-negative)".into());
        }
        if let Weighting::Softmax { temp } = self.weighting {
            if !(temp.is_finite() && temp > 0.0) {
                return Err(format!(
                    "softmax temperature must be positive and finite, got {temp}"
                ));
            }
        }
        if matches!(
            self.selection,
            Selection::TopK(0) | Selection::PositiveTopK(0)
        ) {
            return Err("top k needs k >= 1".into());
        }
        if self.candidates.window == Some(0) {
            return Err("a window needs at least 1 position".into());
        }
        Ok(())
    }

    /// Kept candidates (indices into `scores`, in rank order: score descending, ties by index)
    /// and their weights. `scores` holds every candidate; non-candidates are -inf.
    pub fn weigh(&self, scores: &[f64]) -> Vec<(usize, f64)> {
        let keep_pos = |_: usize, s: f64| s.is_finite() && s > 0.0;
        let keep_any = |_: usize, s: f64| s.is_finite();
        let js = match self.selection {
            Selection::All => top_k(scores, usize::MAX, keep_any),
            Selection::Positive => top_k(scores, usize::MAX, keep_pos),
            Selection::TopK(k) => top_k(scores, k, keep_any),
            Selection::PositiveTopK(k) => top_k(scores, k, keep_pos),
        };
        if js.is_empty() {
            return Vec::new();
        }
        let w: Vec<f64> = match self.weighting {
            Weighting::Damped => {
                let z: f64 = js.iter().map(|&j| scores[j]).sum::<f64>() + 1.0;
                js.iter().map(|&j| scores[j] / z).collect()
            }
            Weighting::UnitSum => {
                let z: f64 = js.iter().map(|&j| scores[j]).sum();
                js.iter().map(|&j| scores[j] / z).collect()
            }
            Weighting::Softmax { temp } => {
                let mx = js
                    .iter()
                    .map(|&j| scores[j])
                    .fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = js
                    .iter()
                    .map(|&j| ((scores[j] - mx) / temp).exp())
                    .collect();
                let z: f64 = e.iter().sum();
                e.into_iter().map(|x| x / z).collect()
            }
            Weighting::Uniform => vec![1.0 / js.len() as f64; js.len()],
        };
        js.into_iter().zip(w).collect()
    }

    /// The checkpoint form (floats as strings).
    pub fn to_json(&self) -> Value {
        let (sel, k) = match self.selection {
            Selection::All => ("all", None),
            Selection::Positive => ("positive", None),
            Selection::TopK(k) => ("top_k", Some(k)),
            Selection::PositiveTopK(k) => ("positive_top_k", Some(k)),
        };
        let (w, temp) = match self.weighting {
            Weighting::Damped => ("damped", None),
            Weighting::UnitSum => ("unit_sum", None),
            Weighting::Softmax { temp } => ("softmax", Some(format!("{temp:?}"))),
            Weighting::Uniform => ("uniform", None),
        };
        json!({"selection": sel, "k": k, "weighting": w, "temp": temp,
               "self": self.candidates.self_node, "start": self.candidates.start, "window": self.candidates.window})
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let s = |k: &str| v.get(k).and_then(Value::as_str);
        let k = v.get("k").and_then(Value::as_u64).map(|x| x as usize);
        let need_k = || k.ok_or_else(|| "attention: top_k selection needs integer k".to_string());
        let selection = match s("selection") {
            Some("all") => Selection::All,
            Some("positive") => Selection::Positive,
            Some("top_k") => Selection::TopK(need_k()?),
            Some("positive_top_k") => Selection::PositiveTopK(need_k()?),
            other => return Err(format!("attention: unknown selection {other:?}")),
        };
        let weighting = match s("weighting") {
            Some("damped") => Weighting::Damped,
            Some("unit_sum") => Weighting::UnitSum,
            Some("uniform") => Weighting::Uniform,
            Some("softmax") => {
                let t = s("temp").ok_or("attention: softmax needs temp, as a string")?;
                Weighting::Softmax {
                    temp: t
                        .parse()
                        .map_err(|_| format!("attention: bad temp {t:?}"))?,
                }
            }
            other => return Err(format!("attention: unknown weighting {other:?}")),
        };
        let b = |key: &str| match v.get(key) {
            None | Some(Value::Null) => Ok(false),
            Some(Value::Bool(x)) => Ok(*x),
            _ => Err(format!("attention: {key} must be a boolean")),
        };
        let window = match v.get("window") {
            None | Some(Value::Null) => None,
            Some(x) => Some(
                x.as_u64()
                    .ok_or("attention: window must be an integer or null")?
                    as usize,
            ),
        };
        let cfg = AttentionConfig {
            candidates: Candidates {
                self_node: b("self")?,
                start: b("start")?,
                window,
            },
            selection,
            weighting,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// One position's attention, for inspection: every candidate's node and raw score, the route,
/// and summary statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct Detail {
    /// (node, raw relevance) for every candidate (START is `route::START_NODE`).
    pub candidates: Vec<(usize, f64)>,
    pub route: Route,
    /// Σ weights.
    pub mass: f64,
    /// Entropy (bits) of the weights normalised to unit mass; 0 for an empty route.
    pub entropy_bits: f64,
    /// 2^entropy: the effective number of nodes read.
    pub effective_reads: f64,
}

impl Detail {
    pub fn new(candidates: Vec<(usize, f64)>, route: Route) -> Self {
        let mass: f64 = route.iter().map(|s| s.weight).sum();
        let entropy_bits = if mass > 0.0 {
            -route
                .iter()
                .map(|s| s.weight / mass)
                .filter(|&p| p > 0.0)
                .map(|p| p * p.log2())
                .sum::<f64>()
        } else {
            0.0
        };
        Detail {
            candidates,
            route,
            mass,
            entropy_bits,
            effective_reads: if mass > 0.0 { entropy_bits.exp2() } else { 0.0 },
        }
    }
}

/// Slots from weighed indices, with an index-to-node map.
pub fn slots(weighed: Vec<(usize, f64)>, node_of: impl Fn(usize) -> usize) -> Route {
    weighed
        .into_iter()
        .map(|(j, w)| Slot {
            node: node_of(j),
            weight: w,
        })
        .collect()
}
