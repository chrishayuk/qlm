//! **Identity (contract C3).** What a mention may be: every candidate node (a Token occurrence, an Entity or a Result)
//! with the strength of the evidence for it and the kind of that evidence. One relation carries it,
//! [`super::selection::names::IDENTITY`], written only by [`super::GraphWrite::Identity`], which sets a mention's whole
//! candidate set in one write (the previous set is replaced). Each edge's evidence kind is the edge's qualifier, one of
//! the closed set [`IdentityReason`] declares; any other qualifier is refused.
//!
//! Weights are unnormalised evidence strengths: [`resolve`] is the one place they are normalised. A set of one
//! candidate is resolved; a set of several is unresolved, and its alternatives coexist. Whether a candidate may be
//! used in current computation is a separate question (eligibility), never encoded here.
//!
//! Identity is a dependency: a mention depends on what it may be, as a Result depends on what it was derived from.
//! [`DEPENDENCY`] lists both relations, and a write that would close a cycle over them is refused.

use super::selection::names::{DERIVED_FROM, IDENTITY};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};

/// The relations a node depends on its targets through. Lifetime, commitment and cycle checks all read this list.
pub const DEPENDENCY: [&str; 2] = [DERIVED_FROM, IDENTITY];

/// The kinds of node a mention may be identified with.
pub const CANDIDATE_KINDS: [NodeKind; 3] = [NodeKind::Token, NodeKind::Entity, NodeKind::Result];

/// The kind of evidence for one identity candidate (the closed set of the identity relation's qualifiers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IdentityReason {
    /// The candidate has the mention's surface form. Never decisive alone.
    Lexical,
    /// The mention introduces the candidate: nothing earlier matched.
    Introduced,
    /// The text states the identity ("X is Y").
    Asserted,
    /// A saying expresses the candidate (the observed value's held Results).
    Said,
    /// An edit set it (a re-point).
    Intervention,
}

impl IdentityReason {
    /// Every reason, in declaration order.
    pub const ALL: [IdentityReason; 5] = [
        IdentityReason::Lexical,
        IdentityReason::Introduced,
        IdentityReason::Asserted,
        IdentityReason::Said,
        IdentityReason::Intervention,
    ];

    /// The interned name of this reason as an identity edge's qualifier.
    pub const fn qualifier(self) -> &'static str {
        match self {
            IdentityReason::Lexical => "identity.reason/lexical",
            IdentityReason::Introduced => "identity.reason/introduced",
            IdentityReason::Asserted => "identity.reason/asserted",
            IdentityReason::Said => "identity.reason/said",
            IdentityReason::Intervention => "identity.reason/intervention",
        }
    }

    /// The reason a qualifier name declares, if it is one of the closed set.
    pub fn from_qualifier(name: &str) -> Option<IdentityReason> {
        Self::ALL.into_iter().find(|r| r.qualifier() == name)
    }
}

/// Why an identity write was refused (nothing was written).
#[derive(Clone, Debug, PartialEq)]
pub enum IdentityRefusal {
    /// The candidate set is empty: a mention with no candidate has no identity write (remove the set instead).
    Empty,
    /// A weight is not finite or not above zero.
    Weight(f64),
    /// A candidate appears twice in the set.
    Duplicate,
    /// A candidate's kind is not one a mention may be ([`CANDIDATE_KINDS`]).
    Kind(NodeKind),
    /// The mention is its own candidate.
    SelfIdentity,
    /// An identity edge was written as a plain edge: identity is written only by an identity write.
    NotByEdge,
}

impl std::fmt::Display for IdentityRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IdentityRefusal::Empty => write!(f, "an identity set needs at least one candidate"),
            IdentityRefusal::Weight(w) => {
                write!(f, "identity weight {w} is not finite and above zero")
            }
            IdentityRefusal::Duplicate => write!(f, "an identity set names a candidate twice"),
            IdentityRefusal::Kind(k) => {
                write!(f, "a mention cannot be identified with a {k:?} node")
            }
            IdentityRefusal::SelfIdentity => write!(f, "a mention cannot be its own identity"),
            IdentityRefusal::NotByEdge => {
                write!(f, "identity edges are written only by an identity write")
            }
        }
    }
}

/// One candidate of a mention's identity set as read from the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub node: NodeId,
    /// Unnormalised evidence strength.
    pub weight: f64,
    pub reason: IdentityReason,
}

/// Why an identity set could not be read.
#[derive(Clone, Debug, PartialEq)]
pub enum IdentityReadError {
    /// An identity edge carries no qualifier, or one outside [`IdentityReason`]'s closed set.
    Qualifier { mention: NodeId, candidate: NodeId },
}

impl std::fmt::Display for IdentityReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IdentityReadError::Qualifier { mention, candidate } => write!(
                f,
                "identity edge {mention} -> {candidate} has no declared evidence kind"
            ),
        }
    }
}

/// The identity set of `mention`, in written order (empty: no identity written).
pub fn candidates(g: &Graph, mention: NodeId) -> Result<Vec<Candidate>, IdentityReadError> {
    let Some(rel) = g.types.get(IDENTITY) else {
        return Ok(Vec::new());
    };
    (g.edges(mention, rel).into_iter())
        .map(|e| {
            let reason = (e.qualifier)
                .and_then(|q| IdentityReason::from_qualifier(g.types.name(q)))
                .ok_or(IdentityReadError::Qualifier {
                    mention,
                    candidate: e.dst,
                })?;
            Ok(Candidate {
                node: e.dst,
                weight: e.weight,
                reason,
            })
        })
        .collect()
}

/// The normalised identity of `mention`: each candidate with its share of the evidence (summing to one). The one
/// normaliser of identity weights. Empty: no identity written.
pub fn resolve(g: &Graph, mention: NodeId) -> Result<Vec<(NodeId, f64)>, IdentityReadError> {
    let set = candidates(g, mention)?;
    // the write refuses weights that are not finite and above zero, so the total is positive
    let total: f64 = set.iter().map(|c| c.weight).sum();
    Ok(set.iter().map(|c| (c.node, c.weight / total)).collect())
}

/// Whether adding the `planned` dependency edges (source, target) closes a cycle, where `existing(s)` gives the
/// targets `s` already depends on that the same list leaves in place. Each planned edge a -> b closes one when b
/// already reaches a. Generic over the node handle, so a list's nodes not yet on the graph are covered.
pub(crate) fn closes_cycle<S: Ord + Copy>(
    planned: &[(S, S)],
    existing: impl Fn(S) -> Vec<S>,
) -> bool {
    use std::collections::BTreeSet;
    let next = |s: S| -> Vec<S> {
        let mut v = existing(s);
        v.extend(planned.iter().filter(|e| e.0 == s).map(|e| e.1));
        v
    };
    planned.iter().any(|&(a, b)| {
        let (mut seen, mut todo) = (BTreeSet::new(), vec![b]);
        while let Some(s) = todo.pop() {
            if s == a {
                return true;
            }
            if seen.insert(s) {
                todo.extend(next(s));
            }
        }
        false
    })
}

#[cfg(test)]
#[path = "identity_tests.rs"]
mod tests;
