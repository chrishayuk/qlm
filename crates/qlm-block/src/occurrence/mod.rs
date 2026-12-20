//! A learned read over observed Token occurrences. The address space of codec 1
//! has three bits each for a forward distance and for query recency. All
//! witnesses belong to the same observed document. No latent assignments
//! are pooled by this operator.
use crate::cycle::{
    selection::Empty, GraphWrite, Opens, Operator, Output, Physical, Place, ReadProposal, Scale,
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
mod lexicon;
pub use edit::{Change, Refusal};
pub(crate) use lexicon::spelling_mass;
pub use lexicon::Binding;
pub const NAME: &str = "occurrence_read";
pub const FEATURE: &str = "occurrence-read/1";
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Read {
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
}
#[derive(Debug)]
pub(crate) struct Observation {
    nodes: Vec<NodeId>,
    words: Vec<u32>,
    paths: Vec<Vec<(usize, usize)>>,
    endpoints: [u64; ADDRESSES],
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

impl Observation {
    pub(crate) fn gather(
        g: &Graph,
        addresses: impl Iterator<Item = usize>,
        mut remaining: usize,
    ) -> Result<Self, String> {
        let nodes = g.token_sequence().map_err(|e| format!("{e:?}"))?;
        if nodes.len() > u64::BITS as usize {
            return Err("occurrence address width exhausted".into());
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
        let mut endpoints = [0; ADDRESSES];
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
                // The writer and logged edits keep one destination per distance.
                // This also bounds saved paths by addresses times tokens.
                let outgoing = g.edges(nodes[i], rel);
                if outgoing.len() > 1 || outgoing.iter().any(|e| e.qualifier.is_some()) {
                    return Err("ambiguous occurrence link".into());
                }
                let walk = Walk {
                    starts: &[nodes[i]],
                    exclude: &[],
                    second: None,
                    combine: Combine::Max,
                    relations: Relations::Only(&[rel]),
                    through: None,
                    scoring: EdgeScore::Weight,
                };
                let found = walk.paths(g, remaining).map_err(|e| format!("{e:?}"))?;
                remaining -= found.len();
                for path in found {
                    if path.weight != 1.0 {
                        return Err("expected an unweighted occurrence link".into());
                    }
                    let j = nodes
                        .iter()
                        .position(|&n| n == path.destination())
                        .ok_or("occurrence destination outside sequence")?;
                    if j < q {
                        paths[a].push((i, j));
                        endpoints[a] |= 1u64 << j;
                    }
                }
            }
        }
        Ok(Self {
            nodes,
            words,
            paths,
            endpoints,
        })
    }
    fn trigger(&self, c: Condition) -> Option<NodeId> {
        let j = self.nodes.len().checked_sub(c.back + 1)?;
        (self.words[j] == c.symbol).then_some(self.nodes[j])
    }
    fn proposal(
        &self,
        policy: &Policy,
        mut witness: impl FnMut(Witness),
    ) -> Result<Option<ReadProposal>, String> {
        let mut mass = [0.0_f64; 64];
        for (index, r) in policy.rules.iter().enumerate() {
            let activation = r.when.and_then(|c| self.trigger(c));
            if r.when.is_some() && activation.is_none() {
                continue;
            }
            let veto = policy
                .veto
                .filter(|(i, _)| *i == index)
                .and_then(|(_, c)| self.trigger(c));
            let mut mask = self.endpoints[r.address];
            if mask == 0 {
                continue;
            }
            let w = WEIGHTS[r.weight];
            let share = (w / (1. - w)) / mask.count_ones() as f64;
            for &(i, j) in &self.paths[r.address] {
                witness(Witness {
                    rule: index,
                    query: self.nodes[self.nodes.len() - 1 - r.address % SIDE],
                    source: self.nodes[i],
                    destination: self.nodes[j],
                    activation,
                    veto,
                    mass: if veto.is_some() { 0. } else { share },
                });
            }
            if veto.is_some() {
                continue;
            }
            while mask != 0 {
                let j = mask.trailing_zeros() as usize;
                mass[j] = mass[j].max(share);
                mask &= mask - 1;
            }
        }
        let z = mass.iter().sum::<f64>();
        if z == 0. {
            return Ok(None);
        }
        let terms = self
            .words
            .iter()
            .zip(mass)
            .filter(|(_, m)| *m > 0.)
            .map(|(&word, m)| (word as usize, m / z))
            .collect();
        let proposal =
            ReadProposal::new(z / (1. + z), terms, Scale::Gate).map_err(|e| format!("{e:?}"))?;
        Ok(Some(proposal))
    }
    pub(crate) fn predict(
        &self,
        policy: &Policy,
        base: &[f64],
        witness: impl FnMut(Witness),
    ) -> Result<Vec<f64>, String> {
        let proposal = self.proposal(policy, witness)?;
        Selection {
            opens: Opens::Always,
            floor: Floor::None,
            empty: Empty::Skip,
        }
        .apply(base, proposal.as_ref())
        .map_err(|e| format!("{e:?}"))
    }
}
impl Read {
    pub fn check(&self, width: usize) -> Result<(), String> {
        let p = &self.policy;
        let valid = |c: Condition| c.back < 3 && (c.symbol as usize) < width - 2;
        if self.version != 1
            || width < 3
            || width != self.width
            || width > u32::MAX as usize
            || !(1..=64).contains(&self.max_tokens)
            || !(1..=65536).contains(&self.max_paths)
            || p.rules.len() > 31
            || p.rules.iter().any(|r| {
                r.address >= ADDRESSES
                    || r.weight >= WEIGHTS.len()
                    || r.when.is_some_and(|c| !valid(c))
            })
            || p.veto.is_some_and(|(i, c)| i >= p.rules.len() || !valid(c))
        {
            return Err("invalid occurrence policy or limits".into());
        }
        Ok(())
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
    pub fn links(&self, g: &Graph) -> Result<Vec<(usize, NodeId, NodeId)>, String> {
        self.check(self.width)?;
        let nodes = g.token_sequence().map_err(|e| format!("{e:?}"))?;
        let mut out = Vec::new();
        for d in self.distances() {
            if let Some(t) = g.types.get(&relation(d)) {
                for &source in &nodes {
                    for e in g.edges(source, t) {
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
    ) -> Result<Vec<f64>, String> {
        self.check(base.len())?;
        if g.token_nodes().len() > self.max_tokens {
            return Err("occurrence token budget".into());
        }
        let frame = Observation::gather(g, self.addresses().into_iter(), self.max_paths)?;
        if frame.words.iter().any(|&w| w as usize >= base.len()) {
            return Err("occurrence outside vocabulary".into());
        }
        frame.predict(&self.policy, base, witness)
    }
}
impl Operator for Read {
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

/// Case-sensitive lexical units. Each ASCII punctuation mark is a symbol.
pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    for ch in text.chars().chain([' ']) {
        if ch.is_ascii_whitespace() || ch.is_ascii_punctuation() {
            if !word.is_empty() {
                out.push(std::mem::take(&mut word));
            }
            if ch.is_ascii_punctuation() {
                out.push(ch.to_string());
            }
        } else {
            word.push(ch);
        }
    }
    out
}
