//! Resolve same-observation support using the existing directed requests.
//! Equal target values, different observation ends or different classes
//! do not license a same-tick replacement.
use super::super::referents::{recorded, Referred};
use super::*;
use crate::cycle::selection::EligibilityError;

pub(super) enum Role {
    /// The last earlier, shadowed request still pointing at this holder.
    Survivor,
    /// A later request that wrote at this holder, possibly since superseded.
    Covering,
}

pub(super) struct Scan<'a> {
    pub g: &'a Graph,
    pub limits: crate::compose::StepLimits,
    pub costs: &'a mut crate::compose::StepCosts,
    pub cancel: &'a dyn Fn() -> bool,
    pub retained: u64,
}

impl Scan<'_> {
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
        recorded(self.g, owner, &mut |nodes_read, extra| {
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

    pub(super) fn same_observation(
        &mut self,
        b: &BindingRequest,
        holder: NodeId,
        role: Role,
    ) -> Result<Option<(BindingRequest, Option<versions::NotCurrentCause>)>, Error> {
        let g = self.g;
        let mut found = None;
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
            if after != matches!(role, Role::Covering) {
                continue;
            }
            let mut at_holder = None;
            let (peer, old) = inspect(
                g,
                n,
                |_| None,
                |version, at| {
                    if at == holder {
                        at_holder = Some(version);
                    }
                },
                |keep| self.pay(keep, 0),
            )?
            .ok_or(Error::Incomplete)?;
            if peer.class != b.class
                || peer.end != b.end
                || peer.tick != b.tick
                || peer.target != b.target
                || peer.holder == b.holder
            {
                continue;
            }
            match role {
                Role::Survivor if old.is_some() => continue,
                Role::Covering if old != Some(holder) => {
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
        Ok(found)
    }
}
