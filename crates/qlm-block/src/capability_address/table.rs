//! The fitted table: counted P(capability | features), its scores, its JSON form and its content id.

use super::features::{check_families, feature_in_families};
use qlm_program::capability::Id;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// The semantics tag hashed into a table's content id.
pub const SEMANTICS: &str = "qlm-capability-address/1";

/// One execution record: the state features at a step, and the capability a successful derivation used there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityRecord {
    pub features: Vec<String>,
    pub capability: Id,
}

/// **Counted capability addressing** (class A: estimated by counting, with its own objective, the likelihood of the
/// records; no gradient, no other component). Multinomial naive Bayes over the state features:
///
/// log P(c | f) ∝ log (n_c + α) + Σ_{f ∈ features} log ((n_{f,c} + α) / (T_c + α V)),
///
/// n_c the records of capability c, n_{f,c} the times feature f was seen with c, T_c = Σ_f n_{f,c}, V the feature
/// vocabulary, α the smoothing. Features never counted are ignored. A capability with no record scores with zero
/// counts (smoothing only). Scores are normalised over the candidates offered, so the table ranks any candidate set.
/// Integer counts in ordered maps: fitting and scoring are deterministic, and the table is content-addressed.
#[derive(Clone, Debug, PartialEq)]
pub struct CapabilityAddress {
    families: Vec<String>,
    smoothing: f64,
    /// Records per capability.
    prior: BTreeMap<Id, u64>,
    /// feature → capability → count.
    counts: BTreeMap<String, BTreeMap<Id, u64>>,
    /// Σ of a capability's feature counts.
    totals: BTreeMap<Id, u64>,
}

fn check_smoothing(s: f64) -> Result<(), String> {
    if s > 0.0 && s.is_finite() {
        Ok(())
    } else {
        Err(format!("smoothing {s} must be finite and > 0"))
    }
}

/// Fits the table from `records` by counting, with add-`smoothing` estimates, reading the feature `families`
/// ([`super::FAMILIES`]). Refused: no records, a smoothing that is not finite and positive, an unknown or repeated
/// family, a record feature no given family emits.
pub fn fit_capability_address(
    records: &[CapabilityRecord],
    smoothing: f64,
    families: &[String],
) -> Result<CapabilityAddress, String> {
    check_smoothing(smoothing)?;
    let families = check_families(families)?;
    if records.is_empty() {
        return Err("no records to fit".into());
    }
    let mut t = CapabilityAddress {
        families,
        smoothing,
        prior: BTreeMap::new(),
        counts: BTreeMap::new(),
        totals: BTreeMap::new(),
    };
    for r in records {
        if let Some(f) = (r.features.iter()).find(|f| !feature_in_families(f, &t.families)) {
            return Err(format!("feature {f:?} is not from the table's families"));
        }
        *t.prior.entry(r.capability).or_default() += 1;
        for f in &r.features {
            *(t.counts.entry(f.clone()).or_default())
                .entry(r.capability)
                .or_default() += 1;
            *t.totals.entry(r.capability).or_default() += 1;
        }
    }
    Ok(t)
}

impl CapabilityAddress {
    /// The feature families the table reads.
    pub fn families(&self) -> &[String] {
        &self.families
    }

    pub fn smoothing(&self) -> f64 {
        self.smoothing
    }

    /// The capabilities with records, in id order, with their record counts.
    pub fn capabilities(&self) -> impl Iterator<Item = (Id, u64)> + '_ {
        self.prior.iter().map(|(&id, &n)| (id, n))
    }

    /// Records counted.
    pub fn records(&self) -> u64 {
        self.prior.values().sum()
    }

    /// The feature vocabulary's size.
    pub fn vocabulary(&self) -> usize {
        self.counts.len()
    }

    /// The log-probabilities of `candidates` given `features`, normalised over the candidates (empty for none). A
    /// candidate given twice scores twice the same; the caller's list order is kept.
    pub fn log_scores(&self, features: &[String], candidates: &[Id]) -> Vec<f64> {
        let a = self.smoothing;
        let v = self.counts.len() as f64;
        let mut s: Vec<f64> = (candidates.iter())
            .map(|c| {
                let n = self.prior.get(c).copied().unwrap_or(0) as f64;
                let total = self.totals.get(c).copied().unwrap_or(0) as f64;
                let mut x = (n + a).ln();
                for f in features {
                    if let Some(row) = self.counts.get(f) {
                        let k = row.get(c).copied().unwrap_or(0) as f64;
                        x += ((k + a) / (total + a * v)).ln();
                    }
                }
                x
            })
            .collect();
        crate::cycle::normalise(&mut s);
        s
    }

    /// The table's JSON form: [`CapabilityAddress::canonical`] with `"id"`, its content id ([`Self::from_json`]
    /// verifies it).
    pub fn to_json(&self) -> Value {
        let mut v = self.canonical();
        v["id"] = json!(self.content_hex());
        v
    }

    /// The canonical form the content id hashes: `{"version": 1, "semantics", "families": [...], "smoothing":
    /// "<decimal>", "capabilities": {ID: records}, "counts": {feature: {ID: count}}}`, every map in key order, the
    /// smoothing a decimal string (no float in a hashed form).
    pub fn canonical(&self) -> Value {
        let ids = |m: &BTreeMap<Id, u64>| -> serde_json::Map<String, Value> {
            m.iter()
                .map(|(id, &n)| (id.to_string(), json!(n)))
                .collect()
        };
        let counts: serde_json::Map<String, Value> = (self.counts.iter())
            .map(|(f, m)| (f.clone(), Value::Object(ids(m))))
            .collect();
        json!({
            "version": 1,
            "semantics": SEMANTICS,
            "families": self.families,
            "smoothing": format!("{:?}", self.smoothing),
            "capabilities": Value::Object(ids(&self.prior)),
            "counts": Value::Object(counts),
        })
    }

    /// The content id: SHA-256 of the canonical form's text (keys in order).
    pub fn content_id(&self) -> [u8; 32] {
        Sha256::digest(self.canonical().to_string().as_bytes()).into()
    }

    /// The content id as 64 lowercase hex digits.
    pub fn content_hex(&self) -> String {
        self.content_id()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// The table from its JSON form, checked whole: version, semantics, families, smoothing, ids, counts (every
    /// feature from the families, every counted capability among `capabilities`, every capability's record count
    /// positive). `"id"` is required and must be the content id of the rest (a table without it is refused, so no
    /// form skips the tamper check).
    pub fn from_json(v: &Value) -> Result<CapabilityAddress, String> {
        let o = v.as_object().ok_or("a capability address is an object")?;
        const KEYS: [&str; 7] = [
            "version",
            "semantics",
            "families",
            "smoothing",
            "capabilities",
            "counts",
            "id",
        ];
        if let Some(k) = o.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(format!("unknown key {k:?}"));
        }
        if o.get("version") != Some(&json!(1)) {
            return Err("version must be 1".into());
        }
        if o.get("semantics") != Some(&json!(SEMANTICS)) {
            return Err(format!("semantics must be {SEMANTICS:?}"));
        }
        let families: Vec<String> = (o.get("families").and_then(Value::as_array))
            .ok_or("families must be a list")?
            .iter()
            .map(|f| f.as_str().map(String::from).ok_or("a family is a string"))
            .collect::<Result<_, _>>()?;
        let checked = check_families(&families)?;
        if checked != families {
            return Err("families must be in canonical order".into());
        }
        let smoothing: f64 = (o.get("smoothing").and_then(Value::as_str))
            .ok_or("smoothing must be a decimal string")?
            .parse()
            .map_err(|_| "smoothing must be a decimal string")?;
        check_smoothing(smoothing)?;
        let ids = |v: Option<&Value>, what: &str| -> Result<BTreeMap<Id, u64>, String> {
            (v.and_then(Value::as_object)
                .ok_or(format!("{what} must be an object"))?)
            .iter()
            .map(|(k, n)| {
                let id: Id = k.parse().map_err(|e| format!("{what}: {e:?}"))?;
                match n.as_u64() {
                    Some(n) if n > 0 => Ok((id, n)),
                    _ => Err(format!("{what}: a count must be a positive integer")),
                }
            })
            .collect()
        };
        let prior = ids(o.get("capabilities"), "capabilities")?;
        if prior.is_empty() {
            return Err("no capabilities".into());
        }
        let mut counts = BTreeMap::new();
        let mut totals: BTreeMap<Id, u64> = BTreeMap::new();
        let c = (o.get("counts").and_then(Value::as_object)).ok_or("counts must be an object")?;
        for (f, m) in c {
            if !feature_in_families(f, &families) {
                return Err(format!("feature {f:?} is not from the table's families"));
            }
            let m = ids(Some(m), "counts")?;
            if let Some(id) = m.keys().find(|id| !prior.contains_key(id)) {
                return Err(format!("counts name {id}, which has no records"));
            }
            for (&id, &n) in &m {
                *totals.entry(id).or_default() += n;
            }
            counts.insert(f.clone(), m);
        }
        let t = CapabilityAddress {
            families,
            smoothing,
            prior,
            counts,
            totals,
        };
        match o.get("id") {
            None => return Err("no \"id\": the content id is required (it is checked)".into()),
            Some(id) if id.as_str() != Some(t.content_hex().as_str()) => {
                return Err("the id is not the table's content id".into());
            }
            Some(_) => {}
        }
        Ok(t)
    }
}
