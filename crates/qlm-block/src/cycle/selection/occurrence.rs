//! A single compatible interpretation, with dependent evidence at repeated
//! Token destinations. Alternatives must be reconciled separately before
//! marginalisation. This reduction neither settles nor retires a witness.
use super::{ReadProposal, Scale, Selection, SelectionError};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::policies::{Walk, WalkPath};
use qlm_wgraph::{Graph, NodeKind, StateError};
use std::collections::{BTreeMap, BTreeSet};

/// One addressed family. The caller supplies the assignment and the evidence
/// behind any local suppression. Suppression does not avoid traversal.
pub struct Contribution<'a> {
    pub branch: Option<NodeId>,
    pub query: NodeId,
    pub address: Walk<'a>,
    pub gate: f64,
    pub suppressed_by: Option<NodeId>,
}

/// Witnesses stay in input order, including duplicate and suppressed paths.
/// The borrowed edge instances cannot survive mutation of the graph.
#[derive(Debug)]
pub struct Support<'g> {
    pub query: NodeId,
    pub suppressed_by: Option<NodeId>,
    pub paths: Vec<WalkPath<'g>>,
    pub mass_per_endpoint: f64,
}

#[derive(Debug)]
pub struct Reconciled<'g> {
    pub branch: Option<NodeId>,
    pub support: Vec<Support<'g>>,
    /// Distinct endpoints with positive mass, in document order.
    pub endpoints: Vec<(NodeId, f64)>,
    pub row: Vec<f64>,
}

#[derive(Debug, PartialEq)]
pub enum Refusal {
    Graph(StateError),
    Selection(SelectionError),
    MixedBranches,
    UnsupportedWeight,
    InvalidGate,
    Cancelled,
}

impl From<StateError> for Refusal {
    fn from(e: StateError) -> Self {
        Self::Graph(e)
    }
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub families: usize,
    pub paths_per_family: usize,
    pub tokens: usize,
}

impl Selection {
    /// Equal shares of a family's odds across its distinct occurrences.
    /// Repeated evidence for one occurrence contributes its strongest share.
    /// Project to vocabulary indices only after this reduction. No top-k cut.
    pub fn reconcile_occurrences<'g>(
        &self,
        g: &'g Graph,
        row: &[f64],
        reads: &[Contribution<'_>],
        limits: Limits,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Reconciled<'g>, Refusal> {
        if reads.len() > limits.families || g.token_nodes().len() > limits.tokens {
            return Err(StateError::Budget("occurrence selection").into());
        }
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let branch = reads.first().and_then(|r| r.branch);
        let mut support = Vec::with_capacity(reads.len());
        let mut masses = BTreeMap::<NodeId, f64>::new();
        for read in reads {
            if cancel() {
                return Err(Refusal::Cancelled);
            }
            if read.branch != branch {
                return Err(Refusal::MixedBranches);
            }
            for n in [branch, Some(read.query), read.suppressed_by]
                .into_iter()
                .flatten()
            {
                if g.kind(n).is_none() {
                    return Err(StateError::NoNode(n).into());
                }
            }
            if !(0.0..1.0).contains(&read.gate) {
                return Err(Refusal::InvalidGate);
            }
            let paths = read.address.paths(g, limits.paths_per_family)?;
            let mut distinct = BTreeSet::new();
            for p in &paths {
                if p.weight != 1.0 {
                    return Err(Refusal::UnsupportedWeight);
                }
                let dst = p.destination();
                if g.kind(dst) != Some(NodeKind::Token) {
                    return Err(StateError::Malformed("expected a Token endpoint").into());
                }
                distinct.insert(dst);
            }
            let mass = if distinct.is_empty() {
                0.
            } else {
                (read.gate / (1. - read.gate)) / distinct.len() as f64
            };
            if read.suppressed_by.is_none() && mass > 0. {
                for dst in distinct {
                    let m = masses.entry(dst).or_default();
                    *m = m.max(mass);
                }
            }
            support.push(Support {
                query: read.query,
                suppressed_by: read.suppressed_by,
                paths,
                mass_per_endpoint: mass,
            });
        }
        let mut endpoints = vec![];
        for n in g.token_sequence()? {
            if cancel() {
                return Err(Refusal::Cancelled);
            }
            if let Some(m) = masses.remove(&n) {
                endpoints.push((n, m));
            }
        }
        if !masses.is_empty() {
            return Err(StateError::Malformed("unindexed endpoint").into());
        }
        let total = endpoints.iter().map(|(_, m)| m).sum::<f64>();
        let proposal = if total == 0. {
            None
        } else {
            let mut terms = Vec::with_capacity(endpoints.len());
            for &(n, m) in &endpoints {
                let word = g
                    .token(n)
                    .and_then(|w| usize::try_from(w).ok())
                    .ok_or(StateError::Malformed("missing endpoint word"))?;
                terms.push((word, m / total));
            }
            Some(
                ReadProposal::new(total / (1. + total), terms, Scale::Gate)
                    .map_err(Refusal::Selection)?,
            )
        };
        let row = self
            .apply(row, proposal.as_ref())
            .map_err(Refusal::Selection)?;
        Ok(Reconciled {
            branch,
            support,
            endpoints,
            row,
        })
    }
}
