//! A slot write's referents (C3, S2a). Every key and value of a slot write is a mention of a word, and its referent
//! comes from the one identity constructor ([`crate::cycle::construct`]) under the stage's declared policy: an
//! Entity on the graph, one this list introduced, or a new one (a `Node` write with its label). A mention node (the
//! Token of the word) gets its whole identity set in the same list ([`GraphWrite::Identity`]), once.
//!
//! A mention whose identity set was written earlier (at its Token's push, S2b) keeps it: the set is reused, never
//! constructed again. A binding needs one referent: a set of several candidates is [`Referred::Several`], and the
//! caller waits ([`crate::cycle::identity::PendingRole::Binding`]), never picks.

use super::{versions, SlotWriteError};
use crate::cycle::construct::{construct, sole, IdentityPolicy, Referent};
use crate::cycle::identity::{self, reference};
use crate::cycle::selection::{EligibilityError, Visit};
use crate::cycle::{GraphWrite, Place, ENTITY_WORD};
use qlm_wgraph::{basics::NodeId, Graph, NodeKind, Provenance};

/// A mention's referent for a binding.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Referred {
    /// Its one referent.
    One(Place),
    /// Several candidates: unresolved.
    Several,
}

/// Only a previously unexamined mention permits fresh construction.
/// Both the first write and a resumed one require the exact eligible
/// endpoint. Candidate count alone cannot establish that it is usable.
pub(super) fn recorded<'g>(
    g: &'g Graph,
    mention: NodeId,
    prior: &mut Option<reference::ValidEndpoint<'g>>,
    verified: Option<reference::ObservedHead>,
    visit: &mut Visit<'_>,
) -> Result<Option<(Referred, reference::ObservedHead)>, SlotWriteError> {
    let refused = |e| match e {
        reference::Refusal::Eligibility(EligibilityError::Cancelled) => SlotWriteError::Cancelled,
        reference::Refusal::Eligibility(EligibilityError::Budget) => {
            SlotWriteError::Sequence(qlm_wgraph::StateError::Budget("binding dependencies"))
        }
        reference::Refusal::Identity(e) => SlotWriteError::IdentityRead(e),
        _ => SlotWriteError::Dependency,
    };
    let current = if let Some(head) = verified.filter(|x| x.owner() == mention) {
        reference::with_verified_pin(g, head, visit)
    } else {
        reference::current(g, mention, None, visit)
    }
    .map_err(refused)?;
    let head = current.verified_owner();
    let set = current.candidates();
    if let Some(c) = set
        .iter()
        .find(|c| g.kind(c.node) != Some(NodeKind::Entity))
    {
        return Err(SlotWriteError::NotEntity(c.node));
    }
    match set.len() {
        0 => match identity::resolve(g, mention).map_err(SlotWriteError::IdentityRead)? {
            identity::Resolution::Unexamined => Ok(None),
            _ => Err(SlotWriteError::Incomplete),
        },
        1 => {
            let entity = current.target(prior, visit).map_err(refused)?;
            Ok(Some((Referred::One(Place::Node(entity)), head)))
        }
        _ => Ok(Some((Referred::Several, head))),
    }
}

/// The referents of one write list being planned.
pub(crate) struct Referents<'a> {
    g: &'a Graph,
    policy: &'a IdentityPolicy,
    /// The Entities this list introduces: (word, node index in the list).
    local: Vec<(u32, usize)>,
    /// The mentions already given their set in this list, with the referent that set gave: a later write naming the
    /// same mention reuses it, never constructs again (which would propose another candidate beside it).
    identified: Vec<(Place, Referred)>,
}

impl<'a> Referents<'a> {
    pub(crate) fn new(g: &'a Graph, policy: &'a IdentityPolicy) -> Self {
        Referents {
            g,
            policy,
            local: Vec::new(),
            identified: Vec::new(),
        }
    }

    /// The referent of a mention of `word` (at `mention`, when it is a node), planning into `list` the Entity it
    /// introduces (with `provenance`) and the mention's identity set.
    pub(crate) fn of(
        &mut self,
        list: &mut Vec<GraphWrite>,
        word: u32,
        mention: Option<Place>,
        provenance: &Provenance,
    ) -> Result<Referred, SlotWriteError> {
        if let Some((_, r)) =
            (mention.as_ref()).and_then(|m| self.identified.iter().find(|(p, _)| p == m))
        {
            return Ok(r.clone());
        }
        if let Some(Place::Node(n)) = &mention {
            if let Some((found, _)) = recorded(self.g, *n, &mut None, None, &mut |_, _| Ok(()))? {
                return Ok(found);
            }
        }
        let set =
            construct(self.g, word, &self.local, self.policy).map_err(SlotWriteError::Identity)?;
        let one = sole(&set);
        let mut placed = Vec::with_capacity(set.len());
        for (r, weight, reason) in set {
            let p = match r {
                Referent::Node(n) => Place::Node(n),
                Referent::Local(i) => Place::New(i),
                Referent::New => {
                    let i = versions::nodes_added(list);
                    list.push(GraphWrite::Node {
                        kind: NodeKind::Entity,
                        provenance: provenance.clone(),
                    });
                    list.push(GraphWrite::Attr {
                        at: Place::New(i),
                        name: ENTITY_WORD.into(),
                        value: qlm_alu::Value::int(word),
                    });
                    self.local.push((word, i));
                    Place::New(i)
                }
            };
            placed.push((p, weight, reason));
        }
        let referred = match one {
            Some(_) => Referred::One(placed[0].0.clone()),
            None => Referred::Several,
        };
        if let Some(m) = mention {
            self.identified.push((m.clone(), referred.clone()));
            list.push(GraphWrite::Identity {
                mention: m,
                candidates: placed,
            });
        }
        Ok(referred)
    }
}
