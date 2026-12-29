//! A reference is the ordinary identity revision written by the producer.
//! The directed identity edge supplies its endpoint. A consumer of that
//! identity pins the revision through the common dependency writer.
//! Inspecting a use never materialises a second copy of the payload.
use super::{IdentityReadError, Resolution};
use crate::cycle::selection::{self, EligibilityError};
use crate::state::{Graph, NodeId};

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
    if !current_node(g, n, visit)?
        || selection::ineligibility_charged(g, n, visit)
            .map_err(Refusal::Eligibility)?
            .is_some()
    {
        return Err(Refusal::Ineligible(n));
    }
    Ok(())
}

fn current_node(g: &Graph, n: NodeId, visit: &mut selection::Visit<'_>) -> Result<bool, Refusal> {
    crate::slots::versions::not_current_charged(g, n, |scratch| visit(1, scratch))
        .map(|v| v.is_none())
        .map_err(Refusal::Eligibility)
}

/// Resolve this exact revision. Never substitute the current head of a
/// superseded owner. Historical inspection uses `revision_candidates`.
pub fn target(g: &Graph, revision: NodeId) -> Result<NodeId, Refusal> {
    if g.kind(revision).is_none() {
        return Err(Refusal::Absent(revision));
    }
    let owner = super::owner(g, revision).ok_or(Refusal::Identity(IdentityReadError::Head {
        mention: revision,
    }))?;
    current(g, owner, Some(revision), &mut |_, _| Ok(()))?.target(&mut None, &mut |_, _| Ok(()))
}

/// Borrow the same graph from checking the revision until resolving the
/// singleton. A consumer cannot replace either the pin or the endpoint.
pub(crate) struct Current<'g> {
    g: &'g Graph,
    owner: NodeId,
    pin: Option<NodeId>,
    choices: Vec<super::Candidate>,
}
/// A history observation for the current edit. Only the checked history
/// and writer preflight can construct one. It says nothing about the
/// eligibility of any candidate. Discard on a potentially relevant write.
#[derive(Clone, Copy)]
pub(crate) struct ObservedHead {
    pub(in crate::cycle) owner: NodeId,
    pub(in crate::cycle) pin: Option<NodeId>,
}

impl ObservedHead {
    pub(crate) fn owner(self) -> NodeId {
        self.owner
    }
    pub(crate) fn revision(self) -> Option<NodeId> {
        self.pin
    }

    pub(crate) fn history<E: From<IdentityReadError>>(
        g: &Graph,
        owner: NodeId,
        visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
    ) -> Result<(Self, Vec<NodeId>), E> {
        let chain = super::checked_history(g, owner, visit)?;
        Ok((
            Self {
                owner,
                pin: chain.first().copied(),
            },
            chain,
        ))
    }
}

pub(crate) fn current<'g>(
    g: &'g Graph,
    owner: NodeId,
    expected: Option<NodeId>,
    visit: &mut selection::Visit<'_>,
) -> Result<Current<'g>, Refusal> {
    let refused = |e| match e {
        EligibilityError::Identity(i) => Refusal::Identity(i),
        other => Refusal::Eligibility(other),
    };
    let (head, chain) = ObservedHead::history(g, owner, visit).map_err(refused)?;
    if let Some(revision) = expected {
        if !chain.contains(&revision) {
            return Err(Refusal::Identity(IdentityReadError::ForeignRevision {
                mention: owner,
                revision,
            }));
        }
        if head.pin != expected {
            return Err(Refusal::Ineligible(revision));
        }
    }
    drop(chain);
    with_verified_pin(g, head, visit)
}
pub(crate) fn with_verified_pin<'g>(
    g: &'g Graph,
    head: ObservedHead,
    visit: &mut selection::Visit<'_>,
) -> Result<Current<'g>, Refusal> {
    let refused = |e| match e {
        EligibilityError::Identity(i) => Refusal::Identity(i),
        other => Refusal::Eligibility(other),
    };
    let ObservedHead { owner, pin } = head;
    let choices = if let Some(r) = pin {
        super::checked_candidates(g, owner, r, visit).map_err(refused)?
    } else {
        vec![]
    };
    Ok(Current {
        g,
        owner,
        pin,
        choices,
    })
}

/// Evidence for the endpoint alone, valid only while this exact graph is
/// immutably borrowed. A second owner must prove its own identity and pin.
pub(crate) struct ValidEndpoint<'g> {
    graph: &'g Graph,
    node: NodeId,
}

impl<'g> Current<'g> {
    pub(crate) fn verified_owner(&self) -> ObservedHead {
        ObservedHead {
            owner: self.owner,
            pin: self.pin,
        }
    }
    pub(crate) fn candidates(&self) -> &[super::Candidate] {
        &self.choices
    }
    pub(crate) fn target(
        self,
        prior: &mut Option<ValidEndpoint<'g>>,
        visit: &mut selection::Visit<'_>,
    ) -> Result<NodeId, Refusal> {
        let Self {
            g,
            owner,
            pin,
            choices,
        } = self;
        let Some(revision) = pin else {
            return Err(Refusal::Identity(IdentityReadError::Head {
                mention: owner,
            }));
        };
        if !current_node(g, owner, visit)? {
            return Err(Refusal::Ineligible(revision));
        }
        let [one] = choices.as_slice() else {
            return Err(Refusal::Unresolved(
                super::resolve(g, owner).map_err(Refusal::Identity)?,
            ));
        };
        let one = *one;
        drop(choices);
        if !one.weight.is_finite()
            || one.weight <= 0.
            || !super::CANDIDATE_KINDS.contains(&g.kind(one.node).ok_or(Refusal::Absent(one.node))?)
        {
            return Err(Refusal::InvalidReference(revision));
        }
        if !prior
            .as_ref()
            .is_some_and(|checked| std::ptr::eq(checked.graph, g) && checked.node == one.node)
        {
            require(g, one.node, visit)?;
            *prior = Some(ValidEndpoint {
                graph: g,
                node: one.node,
            });
        }
        Ok(one.node)
    }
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
        if identity.is_some_and(|rel| {
            g.outgoing(consumer)
                .visits([rel].map(Some), 0)
                .flatten()
                .next()
                .is_some()
        }) {
            return Err(Refusal::InvalidReference(consumer));
        }
        return Ok(vec![]);
    };
    let mut out = vec![];
    let mut previous = None;
    // Full dependencies may predate identification. Identity-only markers
    // always promise an adjacent pin, even for repeated uses of one owner.
    let mut promised = false;
    for e in g
        .outgoing(consumer)
        .visits([derived, identity.unwrap_or(derived)].map(Some), 0)
        .flatten()
    {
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
