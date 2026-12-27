//! A learned read over observed Token occurrences. The address space of codec 1
//! has three bits each for a forward distance and for query recency. All
//! witnesses belong to the same observed document. No latent assignments
//! are pooled by this operator.
use crate::cycle::{
    selection::Empty, GraphWrite, Opens, Operator, Output, Physical, Place, ReadProposal,
    Selection, Settlement,
};
use crate::mix::Floor;
use qlm_program::capability::Id;
use qlm_wgraph::{
    basics::NodeId,
    policies::{Combine, EdgeScore, Relations, Walk},
    Graph,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

mod edit;
mod form;
pub mod gate;
mod lexicon;
mod paths;
pub mod program;
pub mod reuse;
pub(crate) mod witness;
pub use edit::{Change, Refusal};
pub use form::Form;
pub use lexicon::Binding;
pub(crate) use lexicon::{spelling_mass, EMPIRICAL, END_MASS, SPELLING};
pub use program::Program;
pub use reuse::Reuse;
mod error;
pub use error::ReadError;
pub const NAME: &str = "occurrence_read";
pub const FEATURE: &str = "occurrence-read/1";
// Frozen WRRU-004-D growth codec. Three bits per axis, two per
// weight, five for a rule index. Numeric weights travel with the read.
pub(crate) const CONTEXT: usize = 3;
pub(crate) const RULE_LIMIT: usize = (1 << 5) - 1;
// Version 1 admission contract. Destination positions are independent of this limit.
pub(crate) const TOKEN_LIMIT: usize = 64;
pub(crate) const PATH_LIMIT: usize = 65536;
pub(crate) const ARM: &str = "F0";
pub(crate) const RESIDUAL: &str = "<other>";
pub(crate) const SIDE: usize = 8;
pub(crate) const ADDRESSES: usize = SIDE * SIDE;
pub(crate) const WEIGHTS: [f64; 4] = [0.25, 0.5, 0.75, 0.875];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Condition {
    pub back: usize,
    pub symbol: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub address: usize,
    pub weight: usize,
    pub when: Option<Condition>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub rules: Vec<Rule>,
    pub veto: Option<(usize, Condition)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Read {
    pub text: String,
    #[serde(with = "weight_values")]
    pub weights: [f64; 4],
    pub version: u32,
    pub policy: Policy,
    pub max_tokens: usize,
    pub max_paths: usize,
    pub width: usize,
}

/// Positions never stand for node IDs. Multiple matching sources for the
/// same destination all survive, including contributors losing the maximum.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Witness {
    pub rule: usize,
    pub query: NodeId,
    pub source: NodeId,
    pub destination: NodeId,
    pub activation: Option<NodeId>,
    pub veto: Option<NodeId>,
    pub mass: f64,
    pub before_veto: f64,
}
#[derive(Debug)]
pub(crate) struct Observation {
    nodes: Vec<NodeId>,
    words: Vec<u32>,
    paths: Vec<Vec<(usize, usize)>>,
    distinct: [usize; ADDRESSES],
}
pub(crate) const LINKS: [&str; SIDE] = [
    "occurrence.forward.1",
    "occurrence.forward.2",
    "occurrence.forward.3",
    "occurrence.forward.4",
    "occurrence.forward.5",
    "occurrence.forward.6",
    "occurrence.forward.7",
    "occurrence.forward.8",
];
fn relation(d: usize) -> String {
    LINKS[d - 1].into()
}
fn distance(a: usize) -> usize {
    a / SIDE + 1
}
pub(crate) fn writes(nodes: &[NodeId], ds: impl Iterator<Item = usize>) -> Vec<GraphWrite> {
    ds.filter_map(|d| {
        Some(GraphWrite::Edge {
            from: Place::Node(nodes[nodes.len().checked_sub(d)?]),
            relation: relation(d),
            to: Place::Token,
            weight: 1.,
        })
    })
    .collect()
}

pub(crate) fn directed(
    g: &Graph,
    source: NodeId,
    rel: qlm_wgraph::basics::TypeId,
    remaining: usize,
) -> Result<Option<NodeId>, ReadError> {
    // The writer and logged edits keep one destination per distance.
    // This also bounds saved paths by addresses times tokens.
    let mut outgoing = g.relation_edges(source, rel);
    if outgoing.next().is_some_and(|e| e.qualifier.is_some()) || outgoing.next().is_some() {
        return Err("ambiguous occurrence link".into());
    }
    let walk = Walk {
        starts: &[source],
        exclude: &[],
        second: None,
        combine: Combine::Max,
        relations: Relations::Only(&[rel]),
        through: None,
        scoring: EdgeScore::Weight,
    };
    let found = walk.paths(g, remaining).map_err(ReadError::Graph)?;

    if let Some(path) = found.first() {
        if path.weight != 1.0 {
            return Err("expected an unweighted occurrence link".into());
        }

        Ok(Some(path.destination()))
    } else {
        Ok(None)
    }
}
impl Observation {
    pub(crate) fn gather(
        g: &Graph,
        addresses: impl Iterator<Item = usize>,
        mut remaining: usize,
        limit: usize,
    ) -> Result<Self, ReadError> {
        let nodes = g.token_sequence().map_err(ReadError::Graph)?;
        if nodes.len() > limit {
            return Err(ReadError::TokenLimit);
        }
        let words = nodes
            .iter()
            .map(|&n| {
                g.token(n)
                    .and_then(|t| u32::try_from(t).ok())
                    .ok_or("invalid Token")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut paths = vec![vec![]; ADDRESSES];
        let mut distinct = [0; ADDRESSES];
        // Count unique endpoints once per address while retaining every path.
        // Position j can be the destination of multiple redirected links.
        let mut seen = vec![None; nodes.len()];
        for a in addresses {
            let Some(q) = nodes.len().checked_sub(1 + a % SIDE) else {
                continue;
            };
            let Some(rel) = g.types.get(&relation(distance(a))) else {
                continue;
            };
            for i in 0..q {
                if words[i] != words[q] {
                    continue;
                }
                if let Some(dst) = directed(g, nodes[i], rel, remaining)? {
                    remaining -= 1;
                    let j = nodes
                        .iter()
                        .position(|&n| n == dst)
                        .ok_or("occurrence destination outside sequence")?;
                    if j < q {
                        paths[a].push((i, j));
                        if seen[j] != Some(a) {
                            seen[j] = Some(a);
                            distinct[a] += 1;
                        }
                    }
                }
            }
        }
        Ok(Self {
            nodes,
            words,
            paths,
            distinct,
        })
    }
    fn trigger(&self, c: Condition) -> Option<NodeId> {
        let j = self.nodes.len().checked_sub(c.back + 1)?;
        (self.words[j] == c.symbol).then_some(self.nodes[j])
    }
    fn proposal(
        &self,
        policy: &Policy,
        weights: &[f64; 4],
        mut witness: impl FnMut(Witness),
    ) -> Result<Option<ReadProposal>, ReadError> {
        let mass = Combine::Max
            .destinations(self.nodes.len(), |emit| {
                for (index, r) in policy.rules.iter().enumerate() {
                    let activation = r.when.and_then(|c| self.trigger(c));
                    if r.when.is_some() && activation.is_none() {
                        continue;
                    }
                    let veto = policy
                        .veto
                        .filter(|(i, _)| *i == index)
                        .and_then(|(_, c)| self.trigger(c));
                    let count = self.distinct[r.address];
                    if count == 0 {
                        continue;
                    }
                    let w = weights[r.weight];
                    let share = (w / (1. - w)) / count as f64;
                    for &(i, j) in &self.paths[r.address] {
                        witness(Witness {
                            rule: index,
                            query: self.nodes[self.nodes.len() - 1 - r.address % SIDE],
                            source: self.nodes[i],
                            destination: self.nodes[j],
                            activation,
                            veto,
                            before_veto: share,
                            mass: if veto.is_some() { 0. } else { share },
                        });
                        if veto.is_none() {
                            emit(j, share)?;
                        }
                    }
                }
                Ok(())
            })
            .map_err(ReadError::Graph)?;
        // Directed sequence order, including separate occurrences of the same word.
        let z = mass.values().sum::<f64>();
        if z == 0. {
            return Ok(None);
        }
        let terms = mass
            .into_iter()
            .filter(|(_, m)| *m > 0.)
            .map(|(j, m)| (self.words[j], m / z));
        let proposal = crate::copy_read::compute::copy_proposal(z / (1. + z), terms)
            .map_err(ReadError::Selection)?;
        Ok(Some(proposal))
    }
    pub(crate) fn predict(
        &self,
        policy: &Policy,
        weights: &[f64; 4],
        base: &[f64],
        witness: impl FnMut(Witness),
    ) -> Result<Vec<f64>, ReadError> {
        let proposal = self.proposal(policy, weights, witness)?;
        Selection {
            opens: Opens::Always,
            floor: Floor::None,
            empty: Empty::Skip,
        }
        .apply(base, proposal.as_ref())
        .map_err(ReadError::Selection)
    }
}
pub(crate) fn invalid_policy() -> qlm_format::Error {
    qlm_format::Error::Native(qlm_format::NativeRefusal::Unadmitted(
        "config.occurrence_read: invalid or non-native policy",
    ))
}

impl Read {
    pub(crate) fn admitted(
        value: &serde_json::Value,
        version: u64,
        width: Option<usize>,
    ) -> qlm_format::Result<Self> {
        if version != qlm_format::VERSION_NATIVE {
            return Err(invalid_policy());
        }
        let read: Self = serde_json::from_value(value.clone()).map_err(|_| invalid_policy())?;
        read.check(width.unwrap_or(read.width))
            .map_err(|_| invalid_policy())?;
        if serde_json::to_value(&read).map_err(|_| invalid_policy())? != *value {
            return Err(invalid_policy());
        }
        Ok(read)
    }

    pub fn check(&self, width: usize) -> Result<(), ReadError> {
        let p = &self.policy;
        let symbols =
            width.saturating_sub(1 + usize::from(self.text == crate::TextLayer::DOCUMENT_1));
        let valid = |c: Condition| c.back < CONTEXT && (c.symbol as usize) < symbols;
        if self.version != 1
            || !matches!(
                self.text.as_str(),
                crate::TextLayer::DOCUMENT_1 | crate::spell::SENTENCES_1
            )
            || self
                .weights
                .iter()
                .any(|&v| !v.is_finite() || v <= 0. || v >= 1.)
            || width < 3
            || width != self.width
            || width > u32::MAX as usize
            || !(1..=TOKEN_LIMIT).contains(&self.max_tokens)
            || !(1..=PATH_LIMIT).contains(&self.max_paths)
            || p.rules.len() > RULE_LIMIT
            || p.rules.iter().any(|r| {
                r.address >= ADDRESSES
                    || r.weight >= self.weights.len()
                    || r.when.is_some_and(|c| !valid(c))
            })
            || p.veto.is_some_and(|(i, c)| i >= p.rules.len() || !valid(c))
        {
            return Err("invalid occurrence policy or limits".into());
        }
        Ok(())
    }
    /// Physical bound for a session at the declared token budget. One
    /// destination per source and address. Smaller explicit limits still refuse.
    pub fn allowance(&self) -> crate::compose::StepAllowance {
        let base = crate::compose::StepAllowance::STANDARD;
        let addresses = self.addresses().len() as u64;
        crate::compose::StepAllowance {
            nodes_per_token: base.nodes_per_token.max(3 + addresses),
            held_per_token: base.held_per_token.max(4 + 2 * addresses),
            ..base
        }
    }

    fn addresses(&self) -> BTreeSet<usize> {
        self.policy.rules.iter().map(|r| r.address).collect()
    }
    fn distances(&self) -> BTreeSet<usize> {
        self.policy
            .rules
            .iter()
            .map(|r| distance(r.address))
            .collect()
    }
    /// All editable links, including ones that did not contribute to this prediction.
    pub fn links(&self, g: &Graph) -> Result<Vec<(usize, NodeId, NodeId)>, ReadError> {
        self.check(self.width)?;
        let nodes = g.token_sequence().map_err(ReadError::Graph)?;
        let mut out = Vec::new();
        for d in self.distances() {
            if let Some(t) = g.types.get(&relation(d)) {
                for &source in &nodes {
                    for e in g.relation_edges(source, t) {
                        out.push((d, source, e.dst));
                    }
                }
            }
        }
        Ok(out)
    }
    pub fn predict(
        &self,
        g: &Graph,
        base: &[f64],
        witness: impl FnMut(Witness),
    ) -> Result<Vec<f64>, ReadError> {
        self.check(base.len())?;
        if g.token_nodes().len() > self.max_tokens {
            return Err(ReadError::TokenLimit);
        }
        let frame = Observation::gather(
            g,
            self.addresses().into_iter(),
            self.max_paths,
            self.max_tokens,
        )?;
        if frame.words.iter().any(|&w| w as usize >= base.len()) {
            return Err("occurrence outside vocabulary".into());
        }
        frame.predict(&self.policy, &self.weights, base, witness)
    }
}
impl Operator for Read {
    fn requirements(&self) -> (crate::compose::StepAllowance, u64) {
        (self.allowance(), 0)
    }

    fn content(&self) -> Id {
        Id::from_bytes(
            Sha256::digest(serde_json::to_vec(&(FEATURE, self)).expect("integer policy")).into(),
        )
    }
    fn token_room(&self) -> (usize, usize) {
        (0, self.distances().len())
    }
    fn settle(&self, g: &Graph, _: NodeId, _: u32) -> Result<Option<Settlement>, String> {
        self.check(self.width)?;
        let seq = g.token_sequence().map_err(|e| format!("{e:?}"))?;
        if seq.len() >= self.max_tokens {
            return Err("occurrence token budget".into());
        }
        Ok(Some(Settlement {
            rows: vec![],
            writes: writes(&seq, self.distances().into_iter()),
        }))
    }
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        Ok(Output {
            row: self.predict(g, row, |_| {})?,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn work(&self) -> u64 {
        (self.max_tokens * self.policy.rules.len() + self.max_paths + self.width) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        let a = self.addresses().len() as u64;
        Physical {
            nodes_read: 3 * n + a * n,
            held: 4 * n + 2 * self.width as u64 + 2 * (self.max_paths as u64).min(a * n),
        }
    }
}

// Format 3 stores scalar probabilities as canonical decimal strings.
// The wire representation must round-trip each bit and rejects alternate spellings.
mod weight_values {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(values: &[f64; 4], s: S) -> Result<S::Ok, S::Error> {
        values.map(|x| format!("{x:?}")).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f64; 4], D::Error> {
        let mut grid = [0.; 4];
        for (x, raw) in grid.iter_mut().zip(<[String; 4]>::deserialize(d)?) {
            *x = raw.parse().map_err(serde::de::Error::custom)?;
        }
        Ok(grid)
    }
}
