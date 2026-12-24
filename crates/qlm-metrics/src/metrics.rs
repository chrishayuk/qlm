//! Metric accumulators: loss and throughput, the standard capability breakdown, operation
//! counters.

use crate::roles::RoleStats;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::num::NonZeroU64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Off,
    Basic,
    Detailed,
    Trace,
}

/// Sums for one group: tokens, the model's bits, and (where given) a reference model's bits on
/// the same tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sums {
    pub n: u64,
    pub bits: f64,
    /// Tokens that also have a reference model's bits, the model's bits on exactly those
    /// tokens, and the reference's: gaps are computed on matching tokens only.
    pub n_ref: u64,
    pub bits_on_ref: f64,
    pub ref_bits: f64,
}

impl Sums {
    pub fn add(&mut self, o: &Sums) {
        self.n += o.n;
        self.bits += o.bits;
        self.n_ref += o.n_ref;
        self.bits_on_ref += o.bits_on_ref;
        self.ref_bits += o.ref_bits;
    }
    /// Mean gap (model minus reference) over the tokens both scored.
    pub fn gap(&self) -> Option<f64> {
        NonZeroU64::new(self.n_ref).map(|n| (self.bits_on_ref - self.ref_bits) / n.get() as f64)
    }
    pub fn mean(&self) -> Option<f64> {
        NonZeroU64::new(self.n).map(|n| self.bits / n.get() as f64)
    }
    pub fn ref_mean(&self) -> Option<f64> {
        NonZeroU64::new(self.n_ref).map(|n| self.ref_bits / n.get() as f64)
    }
}

/// One scored token and what is known about it.
#[derive(Clone, Copy, Debug)]
pub struct TokenObs {
    /// The model's bits for the token (-log2 p).
    pub bits: f64,
    /// A reference model's bits for the same token, if compared.
    pub ref_bits: Option<f64>,
    /// Position in its sentence (0 = first token).
    pub position: usize,
    /// Frequency rank of the target in the training data (0 = most frequent); None if unseen.
    pub rank: Option<usize>,
    /// The target is the sentence end.
    pub is_end: bool,
    /// The target occurred earlier in the context (story or sentence so far).
    pub seen_before: bool,
}

/// The standard capability breakdown: (group, value) -> sums.
pub fn position_bucket(p: usize) -> &'static str {
    match p {
        0 => "0",
        1 => "1",
        2 => "2",
        3 => "3",
        4 => "4",
        5..=9 => "5-9",
        _ => "10+",
    }
}

pub fn frequency_band(rank: Option<usize>, is_end: bool) -> &'static str {
    if is_end {
        return "END";
    }
    match rank {
        Some(r) if r < 50 => "top 50",
        Some(r) if r < 500 => "51-500",
        Some(_) => "501+",
        None => "unseen",
    }
}

/// A mergeable accumulator of token-level metrics with the standard breakdown, plus named
/// operation counters and role statistics.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub groups: BTreeMap<(String, String), Sums>,
    pub ops: BTreeMap<String, OpStats>,
    pub roles: Option<RoleStats>,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    fn bump(&mut self, g: &str, v: &str, s: &Sums) {
        self.groups
            .entry((g.to_string(), v.to_string()))
            .or_default()
            .add(s);
    }

    pub fn add_token(&mut self, o: &TokenObs) {
        let s = Sums {
            n: 1,
            bits: o.bits,
            n_ref: o.ref_bits.is_some() as u64,
            bits_on_ref: if o.ref_bits.is_some() { o.bits } else { 0.0 },
            ref_bits: o.ref_bits.unwrap_or(0.0),
        };
        self.bump("all", "all", &s);
        self.bump("position", position_bucket(o.position), &s);
        self.bump("target frequency", frequency_band(o.rank, o.is_end), &s);
        self.bump(
            "target earlier in context",
            if o.seen_before { "yes" } else { "no" },
            &s,
        );
    }

    /// Merge another accumulator (all fields are sums). Floating-point addition is not
    /// associative: merging the same shards in a different order may differ in the last bits,
    /// so merge in a fixed shard order (e.g. by shard id) for reproducible totals. Counts merge
    /// exactly. Refuses role statistics of a different model.
    pub fn merge(&mut self, o: &Metrics) -> Result<(), String> {
        // Check everything that can refuse before changing anything: a refused merge leaves
        // this accumulator unchanged.
        if let (Some(m), Some(r)) = (&self.roles, &o.roles) {
            if m.model != r.model || m.mass.len() != r.mass.len() {
                return Err(format!(
                    "role statistics of different models cannot merge ({:?} with {} states, {:?} with {})",
                    m.model,
                    m.mass.len(),
                    r.model,
                    r.mass.len()
                ));
            }
        }
        for (k, s) in &o.groups {
            self.groups.entry(k.clone()).or_default().add(s);
        }
        for (k, s) in &o.ops {
            self.ops.entry(k.clone()).or_default().add(s);
        }
        if let Some(r) = &o.roles {
            match &mut self.roles {
                Some(m) => m.merge(r)?, // cannot fail: checked above
                None => self.roles = Some(r.clone()),
            }
        }
        Ok(())
    }

    pub fn op(&mut self, name: &str, calls: u64, nanos: u64, items: u64) {
        self.ops.entry(name.to_string()).or_default().add(&OpStats {
            calls,
            nanos,
            items,
        });
    }

    pub fn to_json(&self) -> Value {
        let total = self
            .groups
            .get(&("all".into(), "all".into()))
            .copied()
            .unwrap_or_default();
        let gap_total = total.bits_on_ref - total.ref_bits;
        let mut groups = Vec::new();
        for ((g, v), s) in &self.groups {
            let mut m = Map::new();
            m.insert("group".into(), json!(g));
            m.insert("value".into(), json!(v));
            m.insert("tokens".into(), json!(s.n));
            m.insert("share".into(), json!(s.n as f64 / total.n.max(1) as f64));
            m.insert("bits_sum".into(), json!(s.bits));
            m.insert("bits".into(), json!(s.mean()));
            if s.n_ref == s.n && s.n > 0 {
                m.insert("ref_bits_sum".into(), json!(s.ref_bits));
                m.insert("ref_bits".into(), json!(s.ref_mean()));
                m.insert("gap".into(), json!((s.bits - s.ref_bits) / s.n as f64));
                if gap_total != 0.0 {
                    m.insert(
                        "share_of_gap".into(),
                        json!((s.bits - s.ref_bits) / gap_total),
                    );
                }
            }
            groups.push(Value::Object(m));
        }
        let ops: Vec<Value> = self
            .ops
            .iter()
            .map(|(k, s)| json!({"op": k, "calls": s.calls, "seconds": s.nanos as f64 / 1e9, "items": s.items}))
            .collect();
        json!({"groups": groups, "ops": ops, "roles": self.roles.as_ref().map(|r| r.to_json())})
    }

    /// A terminal report (the standard dashboard as text).
    pub fn report(&self, title: &str) -> String {
        let mut out = format!("{title}\n");
        let total = self
            .groups
            .get(&("all".into(), "all".into()))
            .copied()
            .unwrap_or_default();
        let has_ref = total.n_ref > 0;
        out += &format!(
            "{:<28} {:>8} {:>7} {:>9}{}\n",
            "group | value",
            "tokens",
            "share",
            "bits",
            if has_ref {
                "   ref bits        gap  share of gap"
            } else {
                ""
            }
        );
        let gap_total = total.bits_on_ref - total.ref_bits;
        let order = [
            "all",
            "position",
            "target frequency",
            "target earlier in context",
        ];
        for g in order {
            let mut rows: Vec<(&(String, String), &Sums)> =
                self.groups.iter().filter(|((gg, _), _)| gg == g).collect();
            rows.sort_by_key(|((_, v), _)| sort_key(v));
            for ((gg, v), s) in rows {
                let mut line = format!(
                    "{:<28} {:>8} {:>6.1}% {:>9.3}",
                    format!("{gg} | {v}"),
                    s.n,
                    100.0 * s.n as f64 / total.n.max(1) as f64,
                    s.mean().unwrap_or(f64::NAN)
                );
                if has_ref && s.n_ref == s.n {
                    let gap = s.bits - s.ref_bits;
                    line += &format!(
                        " {:>10.3} {:>+10.3} {:>12.1}%",
                        s.ref_mean().unwrap_or(f64::NAN),
                        gap / s.n.max(1) as f64,
                        100.0 * gap
                            / if gap_total != 0.0 {
                                gap_total
                            } else {
                                f64::NAN
                            }
                    );
                }
                out += &line;
                out.push('\n');
            }
        }
        if let Some(r) = &self.roles {
            out += &format!(
                "roles: {} tokens; mean posterior entropy {:.3} bits; states used (mean posterior > 1e-3) {} of {}\n",
                r.n,
                r.entropy_sum / r.n.max(1) as f64,
                r.mass.iter().filter(|&&m| m / r.n.max(1) as f64 > 1e-3).count(),
                r.mass.len()
            );
        }
        for (k, s) in &self.ops {
            out += &format!(
                "op {k}: {} calls, {:.3}s, {} items\n",
                s.calls,
                s.nanos as f64 / 1e9,
                s.items
            );
        }
        out
    }
}

fn sort_key(v: &str) -> (u8, u32, String) {
    // numeric positions first in order, then bands in a fixed order, then the rest
    if let Ok(p) = v.parse::<u32>() {
        return (0, p, String::new());
    }
    let fixed = [
        "5-9", "10+", "top 50", "51-500", "501+", "unseen", "END", "yes", "no", "all",
    ];
    match fixed.iter().position(|f| *f == v) {
        Some(i) => (1, i as u32, String::new()),
        None => (2, 0, v.to_string()),
    }
}

/// Calls, time and items processed by a named operation (all sums).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpStats {
    pub calls: u64,
    pub nanos: u64,
    pub items: u64,
}

impl OpStats {
    pub fn add(&mut self, o: &OpStats) {
        self.calls += o.calls;
        self.nanos += o.nanos;
        self.items += o.items;
    }
}
