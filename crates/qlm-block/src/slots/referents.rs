//! A slot write's referents (C3, S2a). Every key and value of a slot write is a mention of a word, and its referent
//! comes from the one identity constructor ([`crate::cycle::construct`]) under the stage's declared policy: an
//! Entity on the graph, one this list introduced, or a new one (a `Node` write with its label). A mention node (the
//! Token of the word) gets its whole identity set in the same list ([`GraphWrite::Identity`]), once.
//!
//! A mention whose identity set was written earlier (at its Token's push, S2b) keeps it: the set is reused, never
//! constructed again. A binding needs one referent: a set of several candidates is [`Referred::Several`], and the
//! caller waits ([`crate::cycle::identity::PendingRole::Holder`]), never picks.

use super::{versions, SlotWriteError};
use crate::cycle::construct::{construct, sole, IdentityPolicy, Referent};
use crate::cycle::identity::candidates;
use crate::cycle::{GraphWrite, Place, ENTITY_WORD};
use qlm_wgraph::{Graph, NodeKind, Provenance};

/// A mention's referent for a binding.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Referred {
    /// Its one referent.
    One(Place),
    /// Several candidates: unresolved.
    Several,
}

/// The referents of one write list being planned.
pub(crate) struct Referents<'a> {
    g: &'a Graph,
    policy: &'a IdentityPolicy,
    /// The Entities this list introduces: (word, node index in the list).
    local: Vec<(u32, usize)>,
    /// The mentions already given their set in this list.
    identified: Vec<Place>,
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
        if let Some(Place::Node(n)) = &mention {
            let set = candidates(self.g, *n).map_err(|e| SlotWriteError::from(e.to_string()))?;
            if !set.is_empty() {
                if let Some(c) = set
                    .iter()
                    .find(|c| self.g.kind(c.node) != Some(NodeKind::Entity))
                {
                    return Err(SlotWriteError::NotEntity(c.node));
                }
                return Ok(match set.as_slice() {
                    [c] => Referred::One(Place::Node(c.node)),
                    _ => Referred::Several,
                });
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
        if let Some(m) = mention {
            if !self.identified.contains(&m) {
                self.identified.push(m.clone());
                list.push(GraphWrite::Identity {
                    mention: m,
                    candidates: placed.clone(),
                });
            }
        }
        Ok(match one {
            Some(_) => Referred::One(placed.swap_remove(0).0),
            None => Referred::Several,
        })
    }
}
