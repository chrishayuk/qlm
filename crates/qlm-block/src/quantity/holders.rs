//! **Holders** (S3 §1, plan #218): who holds a quantity. A quantity mention's `quantity.holder` edges
//! ([`names::HOLDER`]) point at the holder's own mention Token ("Tom" in "Tom has 3"). The holder's Entity is reached
//! through that Token's identity set (C3), so re-pointing the Token moves the holder, and there is no second identity
//! record. Several holder edges on one mention are joint (Tom *and* Lily have 7), never alternatives: [`holders`]
//! returns all of them and picks none. An unmentioned holder is never invented: a holder edge always points at a real
//! Token.
//!
//! This module reads the relation. The semantic graph (S3) owns it and adds the writers that construct it from text.
//! Supplied interventions use [`crate::compose::edit_request::GraphEditRequest::Holders`] and replay through C1.
//!
//! [`consistent`] is the relationship evidence of D2's supplied-state acceptance: whether a witness's operands are
//! held only by holders of the quantity it explains. Its likelihood goes through [`crate::cycle::identity::posterior`],
//! the one reweighting rule, which D3 also uses with a learned read's offers.

use super::graph::names::{self, HOLDER};
use crate::cycle::identity::{self, IdentityReadError, Resolution};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};
use std::collections::BTreeSet;

/// One holder of a quantity: the Token its holder edge points at, and that Token's referents with their shares
/// ([`identity::resolve`], the one normaliser). Several referents: the holder's identity is unresolved, and a reader
/// marginalises over them.
#[derive(Clone, Debug, PartialEq)]
pub struct Holder {
    pub token: NodeId,
    pub referents: Vec<(NodeId, f64)>,
}

/// Why a quantity's holders could not be read (typed: a reader refuses with it, and never assumes a holder).
#[derive(Clone, Debug, PartialEq)]
pub enum HoldersError {
    /// The holder's Token waits for its referent.
    Pending { token: NodeId, scope: NodeId },
    /// The holder's Token has no identity set: nothing has examined who it is.
    Unidentified { token: NodeId },
    /// A referent of the holder's Token is not an Entity.
    NotEntity { token: NodeId, node: NodeId },
    /// A holder edge points at a node that is not a Token.
    NotToken { node: NodeId },
    /// An operand of a witness has no holder: the evidence cannot speak to it ([`consistent`]).
    Unheld { node: NodeId },
    /// A holder's identity is unresolved where one referent is required ([`consistent`]: consistency over several
    /// referents is a marginal, the D3 read's business, not a set test).
    Unresolved { token: NodeId },
    /// A witness that is not a Result: only a computation has operands whose holders the evidence can speak to.
    NotWitness { node: NodeId },
    /// A Result in a witness's derivation with no operand: missing provenance, never read as full support. (No
    /// operation in the engine takes zero arguments: a constant is an operand node, `crate::invoke::write_constant`.
    /// One that does would need a declared leaf provenance of its own.)
    NoSources { node: NodeId },
    /// An operand that is neither a Result nor a quantity mention.
    NotQuantity { node: NodeId },
    /// A pin has no matching operand or the operand now has another identity.
    InvalidPin { node: NodeId },
    /// The walk through a witness's sources reached a node twice on one path.
    Cycle { node: NodeId },
    /// The identity set could not be read.
    Identity(IdentityReadError),
}

impl std::fmt::Display for HoldersError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HoldersError::Pending { token, scope } => {
                write!(f, "holder Token {token} waits for its referent in {scope}")
            }
            HoldersError::Unidentified { token } => {
                write!(f, "holder Token {token} has no identity set")
            }
            HoldersError::NotEntity { token, node } => {
                write!(f, "holder Token {token}'s referent {node} is not an Entity")
            }
            HoldersError::NotToken { node } => {
                write!(f, "a holder edge points at non-Token {node}")
            }
            HoldersError::Unheld { node } => write!(f, "operand {node} has no holder"),
            HoldersError::Unresolved { token } => {
                write!(f, "holder Token {token} has several referents")
            }
            HoldersError::NotWitness { node } => write!(f, "witness {node} is not a Result"),
            HoldersError::NoSources { node } => write!(f, "Result {node} has no operand"),
            HoldersError::NotQuantity { node } => {
                write!(f, "operand {node} is neither a Result nor a quantity")
            }
            HoldersError::InvalidPin { node } => {
                write!(f, "identity pin {node} is stale or has no operand")
            }
            HoldersError::Cycle { node } => write!(f, "a source cycle through node {node}"),
            HoldersError::Identity(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for HoldersError {}

/// The holders of `mention`, one per holder edge in edge order (none: no holder was said, which is not an error;
/// a caller that needs one refuses itself).
pub fn holders(g: &Graph, mention: NodeId) -> Result<Vec<Holder>, HoldersError> {
    let Some(rel) = g.types.get(HOLDER) else {
        return Ok(Vec::new());
    };
    (g.edges(mention, rel).into_iter())
        .map(|e| {
            let token = e.dst;
            if g.kind(token) != Some(NodeKind::Token) {
                return Err(HoldersError::NotToken { node: token });
            }
            let referents = match identity::resolve(g, token).map_err(HoldersError::Identity)? {
                Resolution::Identified(set) => set,
                Resolution::Pending { scope } => {
                    return Err(HoldersError::Pending { token, scope })
                }
                Resolution::Unexamined => return Err(HoldersError::Unidentified { token }),
            };
            if let Some(&(node, _)) = referents
                .iter()
                .find(|r| g.kind(r.0) != Some(NodeKind::Entity))
            {
                return Err(HoldersError::NotEntity { token, node });
            }
            Ok(Holder { token, referents })
        })
        .collect()
}

/// The one Entity each holder names, refused when a holder is unresolved.
fn entities(hs: &[Holder]) -> Result<BTreeSet<NodeId>, HoldersError> {
    (hs.iter())
        .map(|h| match h.referents.as_slice() {
            [(e, _)] => Ok(*e),
            _ => Err(HoldersError::Unresolved { token: h.token }),
        })
        .collect()
}

/// Whether `witness`'s operands are all held by holders among `of` (the holders of the quantity it explains): the
/// Entities holding the quantity mentions it was derived from, through Results it was derived from, form a subset
/// of `of`'s Entities. "Tom and Sam have 7" is consistent with Tom's 3 + Sam's 4 and not with Tom's 3 + Lily's 4.
/// A mention operand is a leaf: its own holders speak for it (one with an identity set and no holder edge is not
/// followed into its witnesses: the evidence is about what was said to be held, not about an explanation's
/// explanations). Refused, typed: a witness that is not a Result, a Result at any level of the walk with no operand
/// (missing provenance is not support), an operand that is neither a Result nor a quantity, an operand without a
/// holder, and any holder whose referent is unresolved.
pub fn consistent(g: &Graph, witness: NodeId, of: &[Holder]) -> Result<bool, HoldersError> {
    if g.kind(witness) != Some(NodeKind::Result) {
        return Err(HoldersError::NotWitness { node: witness });
    }
    let allowed = entities(of)?;
    let derived = g.types.get(names::DERIVED_FROM);
    let mut held = BTreeSet::new();
    let mut path = BTreeSet::new();
    sources(g, witness, derived, &mut held, &mut path)?;
    Ok(held.is_subset(&allowed))
}

/// The likelihood of `witness` under the holders `of` the quantity it explains, for [`crate::cycle::identity::posterior`]:
/// 1 when consistent, 0 when not, and 1 when no holder was said (no evidence moves nothing, whatever the witness).
/// With evidence, every refusal of [`consistent`] is the caller's: nothing defaults to support.
pub fn likelihood(g: &Graph, witness: NodeId, of: &[Holder]) -> Result<f64, HoldersError> {
    if of.is_empty() {
        return Ok(1.0);
    }
    Ok(if consistent(g, witness, of)? {
        1.0
    } else {
        0.0
    })
}

#[cfg(test)]
#[path = "holders_tests.rs"]
mod tests;

fn sources(
    g: &Graph,
    n: NodeId,
    derived: Option<qlm_wgraph::basics::TypeId>,
    held: &mut BTreeSet<NodeId>,
    path: &mut BTreeSet<NodeId>,
) -> Result<(), HoldersError> {
    if !path.insert(n) {
        return Err(HoldersError::Cycle { node: n });
    }
    let from: Vec<NodeId> = derived
        .map(|r| g.edges(n, r).iter().map(|e| e.dst).collect())
        .unwrap_or_default();
    if from.is_empty() {
        return Err(HoldersError::NoSources { node: n });
    }
    for &s in &from {
        // C1 records a revision beside its operand. A loose pin cannot
        // substitute for that operand, even if its owner is a valid mention.
        if identity::is_revision(g, s) {
            if !identity::read_under_identity(g, n, s).map_err(HoldersError::Identity)?
                || !crate::slots::is_current(g, s)
            {
                return Err(HoldersError::InvalidPin { node: s });
            }
            continue;
        }
        if g.kind(s) == Some(NodeKind::Result) {
            sources(g, s, derived, held, path)?;
        } else if g.kind(s) != Some(NodeKind::Quantity) {
            return Err(HoldersError::NotQuantity { node: s });
        } else {
            let hs = holders(g, s)?;
            if hs.is_empty() {
                return Err(HoldersError::Unheld { node: s });
            }
            held.extend(entities(&hs)?);
        }
    }
    path.remove(&n);
    Ok(())
}
