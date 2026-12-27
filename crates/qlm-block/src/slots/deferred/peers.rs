//! Resolve same-observation support using the existing directed requests.
//! Equal target values, different observation ends or different classes
//! do not license a same-tick replacement.
use super::super::referents::{recorded, Referred};
use super::*;
use crate::cycle::selection::EligibilityError;

/// A proof from one ordered scan of the target links. Only shadowed
/// requests preceding the single writer can share its supersession.
/// Each still resolves its own holder. Drop before any graph write.
#[derive(Default)]
pub(super) struct Coverage {
    earlier: std::collections::BTreeSet<NodeId>,
    writer: Option<NodeId>,
    endpoint: Option<NodeId>,
}

impl Coverage {
    pub(super) fn held(&self) -> u64 {
        self.earlier.len() as u64 + u64::from(self.endpoint.is_some()) * 2
    }

    pub(super) fn covers(&self, b: &BindingRequest, holder: &Referred) -> bool {
        self.endpoint
            .is_some_and(|h| *holder == Referred::One(Place::Node(h)))
            && self.writer != Some(b.holder)
            && self.earlier.contains(&b.node)
    }
}

pub(super) enum Role<'a> {
    /// The last earlier, shadowed request still pointing at this holder.
    Survivor,
    /// A later request that wrote at this holder, possibly since superseded.
    Covering(Option<&'a mut Coverage>),
}

pub(super) struct Scan<'g, 'a> {
    pub g: &'g Graph,
    pub(super) decoded: &'a [Decoded],
    pub limits: crate::compose::StepLimits,
    pub costs: &'a mut crate::compose::StepCosts,
    pub cancel: &'a dyn Fn() -> bool,
    pub retained: u64,
}

impl<'g> Scan<'g, '_> {
    pub(super) fn pay(&mut self, keep: bool, extra: u64) -> Result<(), Error> {
        if !keep && (self.cancel)() {
            return Err(Error::Cancelled);
        }
        self.retained += u64::from(keep);
        self.costs
            .reserve_within(
                self.limits,
                crate::cycle::Physical {
                    nodes_read: u64::from(!keep),
                    held: self.retained + extra,
                },
            )
            .then_some(())
            .ok_or(Error::Sequence(StateError::Budget("binding readiness")))
    }

    pub(super) fn current(&mut self, owner: NodeId) -> Result<Referred, Error> {
        self.resolve(owner, &mut None, None).map(|x| x.0)
    }

    pub(super) fn charge(&mut self, nodes_read: u64, extra: u64) -> Result<(), EligibilityError> {
        if (self.cancel)() {
            return Err(EligibilityError::Cancelled);
        }
        self.costs
            .reserve_within(
                self.limits,
                crate::cycle::Physical {
                    nodes_read,
                    held: self.retained + extra,
                },
            )
            .then_some(())
            .ok_or(EligibilityError::Budget)
    }

    pub(super) fn event_head(
        &mut self,
        event: NodeId,
        writer: &mut crate::cycle::Physical,
    ) -> Result<ObservedHead, Error> {
        let head = crate::cycle::inspect_head(
            self.g,
            event,
            0,
            &mut |reads, extra| {
                self.charge(reads, extra)?;
                writer.nodes_read += reads;
                writer.held = writer.held.max(self.retained + extra);
                Ok(())
            },
            None,
        )
        .map_err(|e| match e {
            EligibilityError::Budget => Error::Sequence(StateError::Budget("binding dependencies")),
            EligibilityError::Cancelled => Error::Cancelled,
            EligibilityError::Identity(i) => Error::IdentityRead(i),
            _ => Error::Dependency,
        })?;
        if head.revision().is_some() {
            self.pay(true, 0)?;
        }
        Ok(head)
    }

    pub(super) fn resolve(
        &mut self,
        owner: NodeId,
        prior: &mut Option<identity::reference::ValidEndpoint<'g>>,
        verified: Option<ObservedHead>,
    ) -> Result<(Referred, ObservedHead), Error> {
        recorded(self.g, owner, prior, verified, &mut |r, h| {
            self.charge(r, h)
        })?
        .ok_or(Error::Incomplete)
    }

    pub(super) fn reserve(&mut self, holder: NodeId) -> Result<(), Error> {
        self.retained += reserve(
            self.g,
            holder,
            self.retained,
            self.limits,
            self.costs,
            self.cancel,
        )?;
        Ok(())
    }

    // During this edit, request nodes receive only appended edges.
    // A write to a peer invalidates its entry. A version retains its
    // state_of even if its payload retires. Multi-holder history
    // still needs the full walk when seeking an earlier holder.
    pub(super) fn event(
        &mut self,
        n: NodeId,
        at: Option<NodeId>,
        found: &mut Option<NodeId>,
    ) -> Result<(BindingRequest, Option<NodeId>), Error> {
        if let Ok(i) = self.decoded.binary_search_by_key(&n, Decoded::id) {
            self.pay(false, 0)?;
            if let Decoded::Live(r, holder) = &self.decoded[i] {
                let earlier = at.is_some_and(|h| h != *holder) && r.effects.len() > 1;
                if !earlier {
                    for _ in 0..r.fields() {
                        self.pay(true, 0)?;
                    }
                    if at == Some(*holder) {
                        *found = r.effect;
                    }
                    return Ok((r.clone(), Some(*holder)));
                }
            }
        }
        inspect(
            self.g,
            n,
            |_| None,
            |version, holder| {
                if at == Some(holder) {
                    *found = Some(version);
                }
            },
            |keep| self.pay(keep, 0),
        )?
        .ok_or(Error::Incomplete)
    }

    pub(super) fn same_observation(
        &mut self,
        b: &BindingRequest,
        holder: NodeId,
        mut role: Role<'_>,
    ) -> Result<Option<(BindingRequest, Option<versions::NotCurrentCause>)>, Error> {
        let g = self.g;
        let mut found = None;
        let mut writers = 0;
        // Target links follow the observation's write order. The last
        // matching link before this request is its predecessor, independent
        // of the allocation order of events and Entities.
        let mut links = g.incoming_visits(b.target, [g.types.get(TARGET)]);
        let mut after = false;
        for _ in 0..links.len() {
            self.pay(false, 0)?;
            let Some(n) = links.next().expect("exact incoming length") else {
                continue;
            };
            if n == b.node {
                if after {
                    return Err(Error::Incomplete);
                }
                after = true;
                continue;
            }
            if after != matches!(role, Role::Covering(_)) {
                continue;
            }
            let mut at_holder = None;
            let (peer, old) = self.event(n, Some(holder), &mut at_holder)?;
            if peer.class != b.class
                || peer.end != b.end
                || peer.tick != b.tick
                || peer.target != b.target
            {
                continue;
            }
            if let Role::Covering(Some(ref mut proof)) = role {
                if old.is_some() {
                    writers += 1;
                } else if writers == 0 {
                    // Retain just the request id. The original fields are
                    // already charged by inspect, including its target link.
                    self.pay(true, 0)?;
                    proof.earlier.insert(n);
                }
            }
            if peer.holder == b.holder {
                continue;
            }
            match role {
                Role::Survivor if old.is_some() => continue,
                Role::Covering(_) if old != Some(holder) => {
                    // A redirect changes the peer's latest endpoint. Its
                    // superseded write still explains why the shadowed
                    // request ended here, but cannot authorise a write.
                    if let Some(v) = at_holder {
                        let status =
                            versions::not_current_charged(g, v, |extra| self.pay(false, extra))?;
                        if status == Some(versions::NotCurrentCause::Superseded) {
                            found = Some((peer, status));
                        }
                    }
                    continue;
                }
                _ => {}
            }
            let current = self.current(peer.holder)?;
            if current == Referred::One(Place::Node(holder)) {
                let status = inactive(g, &peer, |extra| self.pay(false, extra))?;
                found = Some((peer, status));
            }
        }
        if !after {
            return Err(Error::Incomplete);
        }
        if let Role::Covering(Some(proof)) = role {
            if let Some((peer, Some(versions::NotCurrentCause::Superseded))) = &found {
                if writers == 1 && !proof.earlier.is_empty() {
                    self.pay(true, 0)?;
                    self.pay(true, 0)?;
                    proof.writer = Some(peer.holder);
                    proof.endpoint = Some(holder);
                }
            }
            if proof.endpoint.is_none() {
                *proof = Coverage::default();
            }
        }
        Ok(found)
    }
}
