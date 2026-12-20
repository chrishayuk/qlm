use super::*;
/// The caller's caps on the scorer evidence a row request carries (req 40): no defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvidenceCaps {
    /// Returned word starts, including those without a Goal.
    pub max_rows: usize,
    /// Candidates of one read, at most.
    pub max_candidates: usize,
}

/// Which cap a request went past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowCap {
    Rows,
    Candidates,
}

/// Why a row's evidence is refused (typed; a String only at the request's boundary).
#[derive(Clone, Debug, PartialEq)]
pub enum RowsRefusal {
    /// More rows or candidates than the caller's cap.
    OutOfCaps {
        what: RowCap,
        cap: usize,
        needed: usize,
    },
    /// The read's policy gives no terms (a caller's policy, or none).
    NoEvidence,
    /// The policy's evidence does not make the read's own probabilities (on the graph) at item `item`, bit for bit.
    NotTheReadsScores {
        item: usize,
    },
    /// The policy's scores make no distribution (no mass to share, or a score +∞ or NaN).
    NoDistribution,
    /// The scorer refused (an operation without a symbol, terms out of order, ...).
    Policy(crate::cycle::PolicyError),
    /// The read's Results could not be read back from the graph.
    Read(ReadBack),
    NoPolicy,
    NoReads,
    Edited,
    /// Existing session operations that still report text.
    Session(String),
    Count {
        expected: usize,
        actual: usize,
    },
}

impl std::fmt::Display for RowsRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RowsRefusal::OutOfCaps { what, cap, needed } => {
                let what = match what {RowCap::Rows=>"rows", RowCap::Candidates=>"candidates"}; write!(f, "row evidence refused: {needed} {what} past the caller's cap of {cap}")
            }
            RowsRefusal::NoEvidence => {
                write!(f, "row evidence refused: the read's policy gives no terms (a caller's policy)")
            }
            RowsRefusal::NotTheReadsScores { item } => write!(
                f,
                "row evidence refused: the policy's evidence does not make the read's probability of item {item}"
            ),
            RowsRefusal::NoDistribution => write!(f, "row evidence refused: {}", crate::NO_DISTRIBUTION),
            RowsRefusal::Policy(e) => write!(f, "row evidence refused: {e}"),
            RowsRefusal::Read(e) => write!(f, "row evidence readback failed at {e:?}"),
            Self::NoPolicy => f.write_str("no read policy"),
            Self::NoReads => f.write_str("the composition has no computation reads"),
            Self::Edited => f.write_str("fitting rows from a session with graph edits (interventions) are refused"),
            Self::Session(e) => f.write_str(e),
            Self::Count{expected,actual} => write!(f,"expected {expected} evidence entries, received {actual}"),
        }
    }
}

impl std::error::Error for RowsRefusal {}

/// Which graph reconstruction step failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadBack {
    NoQuantityTypes,
    Frame,
    Search,
    Derivations,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoTerms {
    Boolean,
    AcrossSign,
    NoGoal,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CandidateEvidence {
    pub chosen: Option<NodeId>,
    pub policy: crate::PolicyIdentity,
    pub candidates: Vec<CandidateTerms>,
    /// One vector per sentence. None denotes the question.
    pub vectors: std::collections::BTreeMap<Option<usize>, Vec<f64>>,
}

/// One candidate of a read with its scorer terms (req 40): its item index among the read's candidates (derivation
/// order, records first), its node, level, the operations of its derivation tree by name (the earliest step first),
/// its score and the evidence that makes it (`Term::Earlier` names an item index of the same list).
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateTerms {
    pub value: qlm_alu::Value,
    pub probability: f64,
    pub committed: bool,
    pub item: usize,
    pub node: NodeId,
    pub level: usize,
    pub ops: Vec<crate::quantity::Transform>,
    pub earlier_node: Option<NodeId>,
    pub score: f64,
    pub evidence: Evidence,
}

impl CandidateTerms {
    pub fn to_json(&self) -> Json {
        let terms: Vec<Json> = (self.evidence.terms.iter())
            .map(|t| match t {
                Term::Earlier { item, score } => {
                    json!({"earlier": item,"node":self.earlier_node, "score": score})
                }
                Term::Bucket { bucket, weight } => json!({"bucket": bucket, "weight": weight}),
                Term::Dense {
                    block,
                    sentence,
                    value,
                } => json!({"dense": block, "sentence": sentence, "value": value}),
            })
            .collect();
        let ops:Vec<_>=self.ops.iter().map(|op| json!({"name":op.name(),"id":match op {crate::quantity::Transform::Capability{id,..}=>Some(id.to_string()),_=>None}})).collect();
        json!({"value":self.value.to_string(),"probability":self.probability,"committed":self.committed,"item": self.item, "node": self.node, "level": self.level, "ops": ops,
               "score": self.score, "terms": terms})
    }
}

/// The operations of item `i`'s derivation tree by name, the earliest step first.
pub(super) fn tree_ops(items: &[Derivation], i: usize) -> Vec<crate::quantity::Transform> {
    let mut out = Vec::new();
    for o in &items[i].operands {
        if let Operand::Derived(j) = *o {
            out.extend(tree_ops(items, j));
        }
    }
    if let Some(op) = &items[i].op {
        out.push(op.clone());
    }
    out
}
