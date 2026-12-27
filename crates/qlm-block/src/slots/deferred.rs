//! A waiting transition is a graph event with two directed mention links.
//! A marker alone says nothing about the number of independent operations.
//! Recheck only events using the changed mention, in creation order, inside
//! the edit transaction. Graph replay runs that same transition.
use super::{
    versions::{self, BindingWrite, Retain},
    Pins, SlotView, SlotWriteError as Error, TRANSITION,
};
use crate::cycle::{
    identity::{self, PendingRole},
    selection::names::DERIVED_FROM,
    GraphWrite, Place,
};
use qlm_alu::Value;
use qlm_wgraph::{basics::NodeId, Graph, Mode, NodeKind, Provenance, StateError};

use crate::cycle::identity::reference::ObservedHead;
mod peers;

const REQUEST: &str = "slot.binding.request";
pub(crate) const HOLDER: &str = "slot.binding.holder";
pub(crate) const TARGET: &str = "slot.binding.target";
pub(crate) const OBSERVED: &str = "slot.binding.end";
pub(crate) const CLASS: &str = "slot.binding.class";
pub(crate) const TICK: &str = "slot.binding.tick";
pub(crate) const CHECK: &str = "slot.binding.checked";
pub(crate) const WITHDRAWN: &str = "slot.binding.withdrawn";
pub(crate) const DONE: &str = "slot.binding.effect";
pub(crate) const ITSELF: &str = "slot.binding.self";

fn edge(from: Place, relation: &str, to: Place) -> GraphWrite {
    GraphWrite::Edge {
        from,
        relation: relation.into(),
        to,
        weight: 1.,
    }
}

pub(super) fn request(
    list: &mut Vec<GraphWrite>,
    holder: Place,
    target: Place,
    end: Place,
    class: u32,
    tick: u64,
) -> Place {
    let at = Place::New(versions::nodes_added(list));
    list.push(GraphWrite::Node {
        kind: NodeKind::Event,
        provenance: Provenance {
            mode: Mode::Observed,
            by: None,
            op: REQUEST.into(),
        },
    });
    for (role, to) in [(HOLDER, holder), (TARGET, target), (OBSERVED, end)] {
        list.push(edge(at.clone(), role, to));
    }
    for (name, x) in [(CLASS, u64::from(class)), (TICK, tick)] {
        list.push(GraphWrite::Attr {
            at: at.clone(),
            name: name.into(),
            value: Value::Int(x.into()),
        });
    }
    at
}

/// Records that `request` was refused because both its mentions mean `entity`.
pub(super) fn refused_self(request: Place, entity: Place) -> GraphWrite {
    edge(request, ITSELF, entity)
}

/// Every observed binding, whether ready immediately or woken later,
/// records its directed request and both identity uses in one write list.
/// The common edge writer adds the current pins, including for identities
/// introduced earlier in this settlement.
pub(super) fn effect(list: &mut Vec<GraphWrite>, request: Place, new: usize, roles: [Place; 2]) {
    list.push(edge(request.clone(), DONE, Place::New(new)));
    list.push(edge(Place::New(new), DERIVED_FROM, request));
    for owner in roles {
        list.push(edge(Place::New(new), identity::IDENTITY_USE, owner));
    }
}

/// A directed request and its execution record, read from the current graph.
/// Each entry in checks is the triggering identity revision for one unit of
/// readiness work. Only an effect identifies an actual executed write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingRequest {
    pub node: NodeId,
    pub holder: NodeId,
    pub target: NodeId,
    pub end: NodeId,
    pub class: u32,
    pub tick: u64,
    pub checks: Vec<NodeId>,
    /// Every execution in graph insertion order. Earlier results are historical.
    pub effects: Vec<NodeId>,
    /// Previous heads withdrawn by this request when its holder changed.
    pub withdrawals: Vec<NodeId>,
    /// The Entity both mentions meant, once for each time that refused the
    /// binding. History, as effects are: a later edit can still bind it.
    pub self_bindings: Vec<NodeId>,
    /// Last execution, if any. Check eligibility before consuming it.
    pub effect: Option<NodeId>,
}
/// Inspect an event. Other nodes have no binding request.
pub fn binding(g: &Graph, n: NodeId) -> Result<Option<BindingRequest>, Error> {
    Ok(inspect(g, n, |_| None, |_, _| {}, |_| Ok(()))?.map(|(b, _)| b))
}

// Preflight, public inspection and execution decode one event identically.
// Debit each outgoing edge before deciding whether the request retains it.
fn inspect(
    g: &Graph,
    n: NodeId,
    checked: impl Fn(NodeId) -> Option<NodeId>,
    mut observe: impl FnMut(NodeId, NodeId),
    mut visit: impl FnMut(bool) -> Result<(), Error>,
) -> Result<Option<(BindingRequest, Option<NodeId>)>, Error> {
    if g.kind(n) != Some(NodeKind::Event) || !g.provenance(n).is_some_and(|p| p.op == REQUEST) {
        return Ok(None);
    }
    let number = |name| match g.types.get(name).and_then(|ty| g.attr(n, ty)) {
        Some(Value::Int(v)) => u64::try_from(v).map_err(|_| Error::Incomplete),
        _ => Err(Error::Incomplete),
    };
    let mut roles = [None; 3];
    let mut previous = None;
    let [mut checks, mut effects, mut withdrawals, mut self_bindings] =
        [vec![], vec![], vec![], vec![]];
    let names = [HOLDER, TARGET, OBSERVED, CHECK, DONE, WITHDRAWN, ITSELF].map(|r| g.types.get(r));
    let mut links = g.relation_visits(n, names);
    for _ in 0..links.len() {
        // Debit before the predicate, retain only its matches.
        visit(false)?;
        let Some(link) = links.next().expect("exact outbound length") else {
            continue;
        };
        visit(true)?;
        let field = names.iter().position(|r| *r == Some(link.rel));
        let dst = link.dst;
        match field {
            Some(i @ 0..=2) => {
                if g.kind(dst) != Some(NodeKind::Token) || roles[i].replace(dst).is_some() {
                    return Err(Error::Incomplete);
                }
            }
            Some(3) => checks.push(dst),
            Some(4) => {
                let holder = match checked(dst) {
                    Some(h) => h,
                    None => {
                        versions::slot_holder(g, dst, || visit(false))?.ok_or(Error::Incomplete)?
                    }
                };
                observe(dst, holder);
                previous = Some(holder);
                effects.push(dst)
            }
            Some(5) => withdrawals.push(dst),
            Some(6) => self_bindings.push(dst),
            Some(_) => return Err(Error::Incomplete),
            None => {}
        }
    }
    let [Some(holder), Some(target), Some(end)] = roles else {
        return Err(Error::Incomplete);
    };
    Ok(Some((
        BindingRequest {
            node: n,
            holder,
            target,
            end,
            class: number(CLASS)?.try_into().map_err(|_| Error::Incomplete)?,
            tick: number(TICK)?,
            checks,
            effect: effects.last().copied(),
            effects,
            withdrawals,
            self_bindings,
        },
        previous,
    )))
}

fn inactive(
    g: &Graph,
    request: &BindingRequest,
    visit: impl FnMut(u64) -> Result<(), Error>,
) -> Result<Option<versions::NotCurrentCause>, Error> {
    match request.effect {
        None => Ok(None),
        Some(n) => versions::not_current_charged(g, n, visit),
    }
}

mod wake;
pub(crate) use wake::repoint;
use wake::{Decoded, Wake};

/// The document edge allowance bounds one edit's fan-out. The ordinary
/// version, node and edge limits apply to the resulting writes as well.
fn affected(
    g: &Graph,
    mention: NodeId,
    destination: Option<NodeId>,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
    cancel: &dyn Fn() -> bool,
    admitted: &mut u64,
) -> Result<Wake, Error> {
    let mut wake = Wake::default();
    let limit = g.scope_budgets().map_err(Error::Sequence)?.max_edges;
    let roles = [HOLDER, TARGET].map(|name| g.types.get(name));
    if roles == [None, None] {
        return Ok(wake);
    }
    let budget = || Error::Sequence(StateError::Budget("binding readiness"));
    let mut charged = *costs;
    // On refusal the step costs stay untouched. Report the successful
    // reservations up to the refusal separately to the caller.
    let before = costs.nodes_read_bound;
    let mut reserve = |costs: &mut crate::compose::StepCosts, nodes_read, held| {
        if !costs.reserve_within(limits, crate::cycle::Physical { nodes_read, held }) {
            return Err(budget());
        }
        *admitted = costs.nodes_read_bound - before;
        Ok(())
    };
    let mut requests = Vec::new();
    // A single scan for both roles. Charge even a miss. Only the
    // matching incidence list enters scratch or the logical fan-out.
    let mut links = g.incoming_visits(mention, roles);
    for _ in 0..links.len() {
        if cancel() {
            return Err(Error::Cancelled);
        }
        reserve(&mut charged, 1, requests.len() as u64)?;
        let source = links.next().expect("exact incoming length");
        let keep = source.is_some();
        let held = requests.len() + usize::from(keep);
        if held > limit {
            return Err(Error::Sequence(StateError::Budget("binding wake")));
        }
        reserve(&mut charged, 0, held as u64)?;
        if let Some(source) = source {
            requests.push(source);
        }
    }
    let count = requests.len() as u64;
    requests.sort_unstable();
    requests.dedup();
    // All queries here borrow one immutable graph. Share the status of
    // a version, never its requests. Discard the memo before the edit.
    let mut checked =
        std::collections::BTreeMap::<NodeId, (NodeId, Option<versions::NotCurrentCause>)>::new();
    let mut fields = 0;
    let mut live = 0;
    for i in 0..requests.len() {
        let n = requests[i];

        let (b, previous) = inspect(
            g,
            n,
            |v| checked.get(&v).map(|x| x.0),
            |_, _| {},
            |keep| {
                if !keep && cancel() {
                    return Err(Error::Cancelled);
                }
                fields += u64::from(keep);
                reserve(
                    &mut charged,
                    u64::from(!keep),
                    count + fields + 3 * checked.len() as u64,
                )
            },
        )?
        .ok_or(Error::Incomplete)?;
        if let Some(v) = b.effect {
            let saved = checked.len() as u64;
            let obsolete = if let Some(&(_, status)) = checked.get(&v) {
                status
            } else {
                let status = inactive(g, &b, |scratch| {
                    if cancel() {
                        return Err(Error::Cancelled);
                    }
                    reserve(&mut charged, 1, count + fields + 3 * saved + scratch)
                })?;
                reserve(&mut charged, 0, count + fields + 3 * (saved + 1))?;
                checked.insert(v, (previous.ok_or(Error::Incomplete)?, status));
                status
            };
            // A newer version ends the assertion at this holder. A
            // correction of the original holder can still establish
            // the same observation elsewhere, at its original tick.
            // A retired version cannot: settlement refuses that edit.
            let redirect = matches!(
                obsolete,
                Some(versions::NotCurrentCause::Superseded | versions::NotCurrentCause::Retired)
            ) && b.holder == mention
                && destination.is_some()
                && destination != previous;
            // Only written events have a version walk to share. The
            // event fields were charged while decoding. Add the event
            // ID, class, tick, previous holder and reuse flag.
            if destination.is_some() {
                fields += 5;
                reserve(&mut charged, 0, count + fields + 3 * checked.len() as u64)?;
                wake.remember(b, previous.ok_or(Error::Incomplete)?);
            }
            if obsolete.is_some() && !redirect {
                continue;
            }
        }
        requests[live] = n;
        live += 1;
    }
    requests.truncate(live);
    // Release space for ended requests. The reservation above already
    // allows the original vector plus one id per request field.
    *costs = charged;
    wake.ids = requests.into_boxed_slice().into_vec();
    Ok(wake)
}

impl From<identity::IdentityReadError> for Error {
    fn from(e: identity::IdentityReadError) -> Self {
        Self::IdentityRead(e)
    }
}

#[cfg(test)]
use crate::cycle::apply_writes;

#[cfg(test)]
fn resume(
    g: &mut Graph,
    (mention, from_identity): (NodeId, Option<NodeId>),
    requests: impl Into<Wake>,
    max: usize,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
    cancel: &dyn Fn() -> bool,
) -> Result<(), Error> {
    resume_edit(
        &mut qlm_wgraph::TypedWrite::direct(g),
        (mention, from_identity),
        requests,
        max,
        limits,
        costs,
        cancel,
        &mut Default::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn resume_edit(
    g: &mut qlm_wgraph::TypedWrite<'_>,
    (mention, from_identity): (NodeId, Option<NodeId>),
    requests: impl Into<Wake>,
    max: usize,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
    cancel: &dyn Fn() -> bool,
    writer: &mut crate::cycle::Physical,
) -> Result<(), Error> {
    if cancel() {
        return Err(Error::Cancelled);
    }
    let mut requests = requests.into();
    if requests.ids.is_empty() {
        identity::retire_pending(g, mention, PendingRole::Binding).map_err(Error::Sequence)?;
        return Ok(());
    }
    let held = requests.held();
    let (trigger, chain) = ObservedHead::history(g, mention, &mut |nodes_read, extra| {
        if cancel() {
            return Err(Error::Cancelled);
        }
        costs
            .reserve_within(
                limits,
                crate::cycle::Physical {
                    nodes_read,
                    held: held + g.retained() + extra,
                },
            )
            .then_some(())
            .ok_or(Error::Sequence(StateError::Budget("binding readiness")))
    })?;
    let rev = trigger.revision().ok_or(Error::Incomplete)?;
    let chain = if requests.ids.len() > 1 {
        chain
    } else {
        Vec::new()
    };
    let mut held = held + chain.len() as u64;
    g.reserve_scratch(held).map_err(Error::Sequence)?;
    let mut verified = Some(trigger);
    // The trigger is already known. Retain a predecessor list only
    // between requests, never an endpoint eligibility verdict across writes.
    let settle = |decoded: &mut [wake::Decoded],
                  live: &mut u64,
                  g: &mut qlm_wgraph::TypedWrite<'_>,
                  writes: &[GraphWrite],
                  pins: &[ObservedHead],
                  costs: &mut crate::compose::StepCosts,
                  writer: &mut crate::cycle::Physical| {
        // Owners already live in the request. The verified trigger lives
        // in the readiness input. Keep the other revision ids charged
        // alongside the undo journal until the effect has finished.
        let retained = pins
            .iter()
            .filter(|p| p.owner() != mention && p.revision().is_some())
            .count();
        *live -= wake::invalidate_sources(decoded, writes);
        g.reserve_scratch(*live + retained as u64)
            .map_err(Error::Sequence)?;
        crate::cycle::apply_edit(g, writes, writer, pins, &mut |nodes_read, held| {
            costs
                .reserve_within(limits, crate::cycle::Physical { nodes_read, held })
                .then_some(())
                .ok_or(crate::cycle::selection::EligibilityError::Budget)
        })
        .map_err(wake::effect_error)?;
        g.reserve_scratch(*live).map_err(Error::Sequence)?;
        Ok::<_, Error>(wake::preserves_chain(writes, &chain, mention))
    };
    let mut covered = peers::Coverage::default();
    let mut checked_holder = None;
    let mut remaining = requests.ids.into_iter();
    while let Some(n) = remaining.next() {
        if cancel() {
            return Err(Error::Cancelled);
        }
        let mut scan = peers::Scan {
            decoded: &requests.decoded,
            g,
            limits,
            costs,
            cancel,
            retained: held + g.retained() + covered.held() + u64::from(checked_holder.is_some()),
        };
        let (b, previous) = scan.event(n, None, &mut None)?;
        if b.checks.contains(&rev) {
            continue;
        }
        let mut retired = false;
        let redirected = match inactive(g, &b, |scratch| scan.pay(false, scratch))? {
            None => false,
            Some(cause) if b.holder == mention => {
                retired = cause == versions::NotCurrentCause::Retired;
                if !retired && cause != versions::NotCurrentCause::Superseded {
                    continue;
                }
                true
            }
            Some(_) => continue,
        };
        let from = Place::Node(n);
        let check = edge(from.clone(), CHECK, Place::Node(rev));
        use super::referents::Referred;
        // Only the endpoint walk can be shared. Different mentions
        // still check their own history, current owner and candidates.
        let (resolved, h_pin) = if b.target == mention
            && b.holder != mention
            && (remaining.len() > 0 || checked_holder.is_some())
        {
            if checked_holder.is_none() {
                scan.pay(true, 0)?;
            }
            scan.resolve(b.holder, &mut checked_holder, verified)?
        } else {
            scan.resolve(b.holder, &mut None, verified)?
        };
        // The earlier scan validated this exact target and its sole
        // covering writer on the unchanged graph. A different holder,
        // observation or target must still go through ordinary planning.
        if b.target == mention && b.holder != mention && covered.covers(&b, &resolved) {
            continue;
        }
        if verified.is_none_or(|p| p.owner() != b.holder) {
            scan.pay(true, 0)?;
        }
        let (end, t_pin) = scan.resolve(b.target, &mut None, verified)?;
        // Nothing to bind yet: a mention is unresolved, or both mean one
        // Entity and nothing was bound before (as when the span is read).
        // A binding already made is planned below, which refuses that.
        let itself = match (&resolved, &end) {
            (Referred::One(h), Referred::One(t)) if previous.is_none() && h == t => Some(h.clone()),
            _ => None,
        };
        if itself.is_some() || [&resolved, &end].contains(&&Referred::Several) {
            covered = peers::Coverage::default();
            checked_holder = None;
            let mut writes = vec![check];
            writes.extend(itself.map(|e| refused_self(Place::Node(b.node), e)));
            drop(b);
            if !settle(
                &mut requests.decoded,
                &mut held,
                g,
                &writes,
                &[],
                costs,
                writer,
            )? {
                verified = None;
            }
            costs.applications += 1;
            costs.work += 1;
            continue;
        }
        let (holder, target) = match (resolved, end) {
            (Referred::One(Place::Node(h)), Referred::One(Place::Node(t))) => (h, t),
            _ => return Err(Error::Incomplete),
        };
        // Never withdraw a successor. Admission at the new endpoint
        // still goes through the ordinary revision and version checks.
        if redirected && previous == Some(holder) {
            // A same-holder notification is inert even if this request
            // became superseded after the pre-edit incident scan.
            continue;
        }
        if retired {
            // The budget removed what this observation said. Refuse the whole
            // edit: the word must not move away from a binding left behind.
            return Err(Error::Retired { revision: b.tick });
        }
        if b.target != b.holder && verified.is_none_or(|p| p.owner() != b.target) {
            scan.pay(true, 0)?;
        }
        let event_pin = scan.event_head(n, writer)?;
        let observed = [event_pin, h_pin, t_pin];
        let pins = if b.target == b.holder {
            &observed[..2]
        } else {
            &observed[..]
        };
        let moved = previous.filter(|old| !redirected && *old != holder);
        let at = |new| BindingWrite {
            revision: b.tick,
            new,
            observed_at: Some(Place::Node(b.end)),
            provenance: Provenance {
                mode: Mode::Observed,
                by: None,
                op: TRANSITION.into(),
            },
        };
        let view = SlotView::of(g);
        let mut writes = Vec::new();
        // Plan the whole change before applying it. A peer can take
        // over only the departing head, at this very observation.
        let bind = |scan: &mut peers::Scan<'_, '_>,
                    writes: &mut Vec<GraphWrite>,
                    op: &BindingRequest,
                    h,
                    restate: &[NodeId]| {
            let new = versions::nodes_added(writes);
            writes.extend(view.plan_binding(
                Place::Node(h),
                Some(h),
                op.class,
                Place::Node(target),
                Retain::Span {
                    max,
                    pins: &Pins::default(),
                    restate,
                    again: true,
                    charge: &mut |reads, extra| scan.charge(reads, extra),
                },
                at(new),
            )?);
            writes.push(edge(Place::Node(op.node), CHECK, Place::Node(rev)));
            effect(
                writes,
                Place::Node(op.node),
                new,
                [Place::Node(op.holder), Place::Node(op.target)],
            );
            Ok::<_, Error>(())
        };
        let mut effects = 0;
        if let Some(old) = moved {
            scan.reserve(old)?;
            if let Some((peer, _)) = scan.same_observation(&b, old, peers::Role::Survivor)? {
                bind(&mut scan, &mut writes, &peer, old, b.effect.as_slice())?;
                scan.costs.applications += 1;
                scan.costs.work += 1;
            } else {
                writes = view.plan_clear(old, b.class, at(0))?;
                writes.push(edge(from.clone(), WITHDRAWN, Place::New(0)));
            }
            effects += 1;
        }
        scan.reserve(holder)?;
        let restate = match previous {
            Some(old) if old == holder => b.effect.as_slice(),
            Some(_) => b.withdrawals.as_slice(),
            None => &[],
        };
        match bind(&mut scan, &mut writes, &b, holder, restate) {
            Ok(()) => effects += 1,
            Err(Error::Revision) if previous.is_none() => {
                // A restated, shadowed mention remains a distinct
                // request. Never overwrite a later observation.
                covered = peers::Coverage::default();
                let share = b.target == mention && b.holder != mention && remaining.len() > 0;
                match scan.same_observation(
                    &b,
                    holder,
                    peers::Role::Covering(share.then_some(&mut covered)),
                )? {
                    Some((_, None)) => writes.push(check),
                    // The covering write has a successor. A notification
                    // about its old holder must leave both requests inert.
                    Some((_, Some(versions::NotCurrentCause::Superseded)))
                        if b.holder != mention || from_identity == Some(holder) =>
                    {
                        continue
                    }
                    _ => return Err(Error::Revision),
                }
            }
            Err(e) => return Err(e),
        }
        if cancel() {
            return Err(Error::Cancelled);
        }
        covered = peers::Coverage::default();
        checked_holder = None;
        drop(b);
        #[cfg(test)]
        writes.append(&mut requests.first_effects);
        if !settle(
            &mut requests.decoded,
            &mut held,
            g,
            &writes,
            pins,
            costs,
            writer,
        )? {
            verified = None;
        }
        costs.applications += 1 + effects;
        costs.work += 1 + effects;
    }
    if cancel() {
        return Err(Error::Cancelled);
    }
    identity::retire_pending(g, mention, PendingRole::Binding).map_err(Error::Sequence)?;
    Ok(())
}

fn reserve(
    g: &Graph,
    holder: NodeId,
    held: u64,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
    cancel: &dyn Fn() -> bool,
) -> Result<u64, Error> {
    let mut state = 0;
    if let Some(r) = g.types.get(crate::effects::state::names::STATE_OF) {
        // Only the number of versions enters the reservation. Debit
        // the index lookup once, then the full footprint below.
        if cancel() {
            return Err(Error::Cancelled);
        }
        if !costs.reserve_within(
            limits,
            crate::cycle::Physical {
                nodes_read: 1,
                held,
            },
        ) {
            return Err(Error::Sequence(StateError::Budget("binding effect")));
        }
        state = g.incoming_sources(holder, r).len() as u64;
    }
    // Each state version may lead to a value. Count both endpoints.
    let footprint = 2 + 2 * state;
    if !costs.reserve_within(
        limits,
        crate::cycle::Physical {
            nodes_read: footprint,
            held: held + footprint,
        },
    ) {
        return Err(Error::Sequence(StateError::Budget("binding effect")));
    }
    Ok(footprint)
}

#[cfg(test)]
mod tests;
