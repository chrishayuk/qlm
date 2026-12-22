//! A reference is the ordinary identity revision written by the producer.
//! The directed identity edge supplies its endpoint. A consumer of that
//! identity pins the revision through the common dependency writer.
//! Inspecting a use never materialises a second copy of the payload.
use super::{IdentityReadError, Resolution};
use crate::cycle::selection::{self, EligibilityError};
use qlm_wgraph::{basics::NodeId, Graph};

#[derive(Debug, PartialEq)]
pub enum Refusal {
    Identity(IdentityReadError),
    Eligibility(EligibilityError),
    Unresolved(Resolution),
    Absent(NodeId),
    Ineligible(NodeId),
    InvalidReference(NodeId),
}

fn require(g: &Graph, n: NodeId, visit: &mut selection::Visit<'_>) -> Result<(), Refusal> {
    if g.kind(n).is_none() {
        return Err(Refusal::Absent(n));
    }
    if !crate::slots::is_current(g, n)
        || selection::ineligibility_charged(g, n, visit)
            .map_err(Refusal::Eligibility)?
            .is_some()
    {
        return Err(Refusal::Ineligible(n));
    }
    Ok(())
}

/// Resolve this exact revision. Never substitute the current head of a
/// superseded owner. Historical inspection uses `revision_candidates`.
pub fn target(g: &Graph, revision: NodeId) -> Result<NodeId, Refusal> {
    target_charged(g, revision, &mut |_, _| Ok(()))
}

pub(crate) fn target_charged(
    g: &Graph,
    revision: NodeId,
    visit: &mut selection::Visit<'_>,
) -> Result<NodeId, Refusal> {
    if g.kind(revision).is_none() {
        return Err(Refusal::Absent(revision));
    }
    let owner = super::pin_owner(g, revision).map_err(Refusal::Identity)?;
    if !crate::slots::is_current(g, owner)
        || super::revision(g, owner).map_err(Refusal::Identity)? != Some(revision)
    {
        return Err(Refusal::Ineligible(revision));
    }
    let choices = super::revision_candidates(g, owner, revision).map_err(Refusal::Identity)?;
    let [one] = choices.as_slice() else {
        return Err(Refusal::Unresolved(
            super::resolve(g, owner).map_err(Refusal::Identity)?,
        ));
    };
    if !one.weight.is_finite()
        || one.weight <= 0.
        || !super::CANDIDATE_KINDS.contains(&g.kind(one.node).ok_or(Refusal::Absent(one.node))?)
    {
        return Err(Refusal::InvalidReference(revision));
    }
    require(g, one.node, visit)?;
    Ok(one.node)
}

/// The ordered dependency join on one computation. Repeated roles
/// retain separate entries even when owner, revision and endpoint agree.
/// Slot effects order holder before target. Goal records retain operand
/// order among the identified inputs. Unresolved alternatives stay a set.
#[derive(Debug, Clone, PartialEq)]
pub struct Use {
    pub owner: NodeId,
    pub revision: NodeId,
    pub candidates: Vec<super::Candidate>,
}

/// Historical support, including superseded uses. A current consumer must
/// also check its own eligibility and call [`target`] on the pinned revision.
pub fn uses(g: &Graph, consumer: NodeId) -> Result<Vec<Use>, Refusal> {
    if g.kind(consumer).is_none() {
        return Err(Refusal::Absent(consumer));
    }
    let identity = g.types.get(super::IDENTITY_USE);
    let Some(derived) = g.types.get(selection::names::DERIVED_FROM) else {
        if identity.is_some_and(|rel| g.relations(consumer, [rel]).next().is_some()) {
            return Err(Refusal::InvalidReference(consumer));
        }
        return Ok(vec![]);
    };
    let mut out = vec![];
    let mut previous = None;
    // Full dependencies may predate identification. Identity-only markers
    // always promise an adjacent pin, even for repeated uses of one owner.
    let mut promised = false;
    for e in g.relations(consumer, [derived, identity.unwrap_or(derived)]) {
        if e.rel == derived && super::is_revision(g, e.dst) {
            let owner = super::pin_owner(g, e.dst).map_err(Refusal::Identity)?;
            if previous != Some(owner) {
                return Err(Refusal::InvalidReference(consumer));
            }
            out.push(Use {
                owner,
                revision: e.dst,
                candidates: super::revision_candidates(g, owner, e.dst)
                    .map_err(Refusal::Identity)?,
            });
            previous = None;
            promised = false;
        } else if promised {
            return Err(Refusal::InvalidReference(consumer));
        } else {
            promised = Some(e.rel) == identity;
            previous = Some(e.dst);
        }
    }
    if promised {
        return Err(Refusal::InvalidReference(consumer));
    }
    Ok(out)
}
