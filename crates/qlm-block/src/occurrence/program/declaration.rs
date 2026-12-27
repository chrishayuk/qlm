//! What a program read declares: its members and the weights that mix them.
use super::super::reuse::decimal;
use qlm_program::capability::Id;
use serde::{Deserialize, Serialize};

/// How far the shares may sum from 1.
pub const SHARE_TOLERANCE: f64 = 1e-12;

/// The numerical limits of one execution, all declared by the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub result_bits: u64,
    pub work_bits: u64,
    pub store_bits: u64,
    pub trace_bits: u64,
}

impl Limits {
    pub(crate) fn within(&self, most: &Limits) -> bool {
        let pairs = [
            (self.result_bits, most.result_bits),
            (self.work_bits, most.work_bits),
            (self.store_bits, most.store_bits),
            (self.trace_bits, most.trace_bits),
        ];
        pairs.iter().all(|(x, most)| (1..=*most).contains(x))
    }
}

/// One supplied program of a policy: what it runs, the words it names and its limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub capability: Id,
    /// The words the program names, in the order of its symbols.
    pub symbols: Vec<String>,
    pub limits: Limits,
}

/// A member as a section spells it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Declared {
    /// The content id of the operation, in the checkpoint's `capabilities` section.
    pub(crate) capability: String,
    pub(crate) symbols: Vec<String>,
    pub(crate) limits: Limits,
}

impl Declared {
    pub(crate) fn id(&self) -> Option<Id> {
        // the canonical spelling only
        let id: Id = self.capability.parse().ok()?;
        (id.to_string() == self.capability).then_some(id)
    }
}

/// The weights that mix the members' decisions with the row below: fitted (provenance in the section's record) or
/// supplied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weights {
    /// The members' part of the mass when every member decides. In (0, 1).
    #[serde(with = "decimal")]
    pub lambda: f64,
    /// One share for each member, in member order, at least 0 and summing to 1.
    #[serde(with = "decimals")]
    pub shares: Vec<f64>,
}

impl Weights {
    pub fn valid(&self, members: usize) -> bool {
        let sum: f64 = self.shares.iter().sum();
        self.lambda > 0.0
            && self.lambda < 1.0
            && self.shares.len() == members
            && self.shares.iter().all(|s| s.is_finite() && *s >= 0.0)
            && (sum - 1.0).abs() <= SHARE_TOLERANCE
    }
}

mod decimals {
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(x: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let v: Vec<String> = x.iter().map(|x| format!("{x:?}")).collect();
        v.serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let v = Vec::<String>::deserialize(d)?;
        v.iter()
            .map(|x| x.parse().map_err(D::Error::custom))
            .collect()
    }
}
