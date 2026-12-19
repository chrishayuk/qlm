//! **Identity construction (C3, S2).** The one producer of a mention's identity set: [`construct`] proposes every
//! candidate a word's mention may be, each with the evidence's strength and kind, under an [`IdentityPolicy`] that
//! is model data (a checkpoint's `slot_rules.identity`; refused when absent, never defaulted).
//!
//! - **Lexical:** every Entity labelled with the word ([`super::ENTITY_WORD`]), on the graph or introduced earlier
//!   in the same list, in node order. The label never identifies a node on its own: it only proposes it.
//! - **Introduced:** a new Entity, at [`IdentityPolicy::introduced`] when no lexical candidate exists and at
//!   [`IdentityPolicy::introduced_beside`] beside them (0 omits it: an identity weight is above zero).
//! - More candidates than [`IdentityPolicy::max_candidates`] is a refusal ([`ConstructError::TooMany`]), never a
//!   truncation.
//!
//! The policy `{lexical: 1, introduced: 1, introduced_beside: 0, max_candidates: 1}` is one Entity per word, created
//! at the word's first mention (B2Y's semantics, stated as data). A set of several candidates is unresolved: a caller
//! that needs one referent refuses it ([`sole`]), never picks one.

use super::identity::IdentityReason;
use super::writes::ENTITY_WORD;
use qlm_alu::{BigInt, Value};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};

/// The keys of the policy's checkpoint form (`slot_rules.identity`).
pub mod keys {
    pub const IDENTITY: &str = "identity";
    pub const LEXICAL: &str = "lexical";
    pub const INTRODUCED: &str = "introduced";
    pub const INTRODUCED_BESIDE: &str = "introduced_beside";
    pub const MAX_CANDIDATES: &str = "max_candidates";
    pub const MAX_ASSIGNMENTS: &str = "max_assignments";
}

/// How a mention's identity set is constructed (model data).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdentityPolicy {
    /// The weight of each lexical candidate (above zero).
    pub lexical: f64,
    /// The weight of a new Entity when no lexical candidate exists (above zero: a first mention introduces).
    pub introduced: f64,
    /// The weight of a new Entity beside lexical candidates (0: none is proposed).
    pub introduced_beside: f64,
    /// The most candidates a set may hold (at least one).
    pub max_candidates: usize,
    /// The most identity assignments one read may marginalise over (at least one): the product of its focus
    /// mentions' set sizes. A read over more is refused, never truncated (C3, S2b).
    pub max_assignments: usize,
}

/// Why a policy is not one [`construct`] can run.
#[derive(Clone, Debug, PartialEq)]
pub enum PolicyError {
    /// A weight that is not finite, or not above zero where it must be (named).
    Weight { name: &'static str, value: f64 },
    /// `max_candidates` is 0.
    NoCandidates,
    /// `max_assignments` is 0.
    NoAssignments,
}

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PolicyError::Weight { name, value } => {
                write!(f, "identity policy: {name} = {value} is not a valid weight")
            }
            PolicyError::NoCandidates => {
                write!(f, "identity policy: max_candidates must be at least 1")
            }
            PolicyError::NoAssignments => {
                write!(f, "identity policy: max_assignments must be at least 1")
            }
        }
    }
}

impl IdentityPolicy {
    /// Checks every field: `lexical` and `introduced` finite and above zero, `introduced_beside` finite and not
    /// negative, `max_candidates` and `max_assignments` at least one.
    pub fn check(&self) -> Result<(), PolicyError> {
        let positive = [
            (keys::LEXICAL, self.lexical),
            (keys::INTRODUCED, self.introduced),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(PolicyError::Weight { name, value });
            }
        }
        let beside = self.introduced_beside;
        if !(beside.is_finite() && beside >= 0.0) {
            return Err(PolicyError::Weight {
                name: keys::INTRODUCED_BESIDE,
                value: beside,
            });
        }
        match (self.max_candidates, self.max_assignments) {
            (0, _) => Err(PolicyError::NoCandidates),
            (_, 0) => Err(PolicyError::NoAssignments),
            _ => Ok(()),
        }
    }
}

/// What a candidate is: an Entity on the graph, one the same list introduced (the `i`-th node it adds), or a new
/// Entity to introduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Referent {
    Node(NodeId),
    Local(usize),
    New,
}

/// Why no identity set was constructed.
#[derive(Clone, Debug, PartialEq)]
pub enum ConstructError {
    Policy(PolicyError),
    /// The word's candidates exceed the policy's bound.
    TooMany {
        word: u32,
        candidates: usize,
        max: usize,
    },
}

impl std::fmt::Display for ConstructError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConstructError::Policy(p) => write!(f, "{p}"),
            ConstructError::TooMany {
                word,
                candidates,
                max,
            } => write!(
                f,
                "word {word} has {candidates} identity candidates, more than the policy's {max}"
            ),
        }
    }
}

/// The Entity nodes labelled with `word`, in node order.
pub fn labelled(g: &Graph, word: u32) -> Vec<NodeId> {
    let Some(label) = g.types.get(ENTITY_WORD) else {
        return Vec::new();
    };
    (g.with_attr(label, &Value::Int(BigInt::from(word)))
        .into_iter())
    .filter(|&n| g.kind(n) == Some(NodeKind::Entity))
    .collect()
}

/// The identity set of a mention of `word`: its lexical candidates (labelled Entities on `g`, then those the list
/// being planned introduced, `local`: (word, node index)) and, as the policy says, a new Entity. Refused: an invalid
/// policy, more candidates than the policy allows.
pub fn construct(
    g: &Graph,
    word: u32,
    local: &[(u32, usize)],
    policy: &IdentityPolicy,
) -> Result<Vec<(Referent, f64, IdentityReason)>, ConstructError> {
    policy.check().map_err(ConstructError::Policy)?;
    let mut set: Vec<(Referent, f64, IdentityReason)> = (labelled(g, word).into_iter())
        .map(Referent::Node)
        .chain(
            local
                .iter()
                .filter(|l| l.0 == word)
                .map(|l| Referent::Local(l.1)),
        )
        .map(|r| (r, policy.lexical, IdentityReason::Lexical))
        .collect();
    let introduced = match set.is_empty() {
        true => policy.introduced,
        false => policy.introduced_beside,
    };
    if introduced > 0.0 {
        set.push((Referent::New, introduced, IdentityReason::Introduced));
    }
    match set.len() > policy.max_candidates {
        true => Err(ConstructError::TooMany {
            word,
            candidates: set.len(),
            max: policy.max_candidates,
        }),
        false => Ok(set),
    }
}

/// The one referent of a resolved set (exactly one candidate); None for an unresolved one, never a pick.
pub fn sole(set: &[(Referent, f64, IdentityReason)]) -> Option<Referent> {
    match set {
        [(r, _, _)] => Some(*r),
        _ => None,
    }
}

#[cfg(test)]
#[path = "construct_tests.rs"]
mod tests;
