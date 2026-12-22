//! A waiting transition is a graph event with two directed mention links.
//! A marker alone says nothing about the number of independent operations.
//! Recheck only events using the changed mention, in creation order, inside
//! the edit transaction. Graph replay runs that same transition.
use super::{
    versions::{self, BindingWrite, Retain},
    Pins, SlotView, SlotWriteError as Error, TRANSITION,
};
use crate::cycle::{
    apply_writes,
    identity::{self, PendingRole},
    selection::names::DERIVED_FROM,
    GraphWrite, Place,
};
use qlm_alu::Value;
use qlm_wgraph::{basics::NodeId, Graph, Mode, NodeKind, Provenance, StateError};

const REQUEST: &str = "slot.binding.request";
pub(crate) const HOLDER: &str = "slot.binding.holder";
pub(crate) const TARGET: &str = "slot.binding.target";
pub(crate) const OBSERVED: &str = "slot.binding.end";
pub(crate) const CLASS: &str = "slot.binding.class";
pub(crate) const TICK: &str = "slot.binding.tick";
pub(crate) const CHECK: &str = "slot.binding.checked";
pub(crate) const WITHDRAWN: &str = "slot.binding.withdrawn";
pub(crate) const DONE: &str = "slot.binding.effect";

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
    /// Last execution, if any. Check eligibility before consuming it.
    pub effect: Option<NodeId>,
}
fn targets<'g>(g: &'g Graph, n: NodeId, rel: &str) -> impl DoubleEndedIterator<Item = NodeId> + 'g {
    g.types
        .get(rel)
        .into_iter()
        .flat_map(move |ty| g.relation_edges(n, ty))
        .map(|e| e.dst)
}

fn links(g: &Graph, n: NodeId, rel: &str) -> Vec<NodeId> {
    targets(g, n, rel).collect()
}

/// Inspect an event. Other nodes have no binding request.
pub fn binding(g: &Graph, n: NodeId) -> Result<Option<BindingRequest>, Error> {
    inspect(g, n, |_| Ok(()))
}

// Preflight, public inspection and execution decode one event identically.
// Debit each outgoing edge before deciding whether the request retains it.
fn inspect(
    g: &Graph,
    n: NodeId,
    mut visit: impl FnMut(bool) -> Result<(), Error>,
) -> Result<Option<BindingRequest>, Error> {
    if g.kind(n) != Some(NodeKind::Event) || !g.provenance(n).is_some_and(|p| p.op == REQUEST) {
        return Ok(None);
    }
    let number = |name| match g.types.get(name).and_then(|ty| g.attr(n, ty)) {
        Some(Value::Int(v)) => u64::try_from(v).map_err(|_| Error::Incomplete),
        _ => Err(Error::Incomplete),
    };
    let mut roles = [None; 3];
    let [mut checks, mut effects, mut withdrawals] = [vec![], vec![], vec![]];
    let names = [HOLDER, TARGET, OBSERVED, CHECK, DONE, WITHDRAWN].map(|r| g.types.get(r));
    for link in g.relation_visits(n, names) {
        visit(link.is_some())?;
        let Some(link) = link else {
            continue;
        };
        let field = names.iter().position(|r| *r == Some(link.rel));
        let dst = link.dst;
        match field {
            Some(i @ 0..=2) => {
                if g.kind(dst) != Some(NodeKind::Token) || roles[i].replace(dst).is_some() {
                    return Err(Error::Incomplete);
                }
            }
            Some(3) => checks.push(dst),
            Some(4) if versions::is_version(g, dst) => effects.push(dst),
            Some(5) => withdrawals.push(dst),
            Some(_) => return Err(Error::Incomplete),
            None => {}
        }
    }
    let [Some(holder), Some(target), Some(end)] = roles else {
        return Err(Error::Incomplete);
    };
    Ok(Some(BindingRequest {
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
    }))
}

fn ended(
    g: &Graph,
    request: &BindingRequest,
    visit: impl FnMut() -> Result<(), Error>,
) -> Result<bool, Error> {
    match request.effect {
        None => Ok(false),
        Some(n) => Ok(versions::not_current_charged(g, n, visit)?.is_some()),
    }
}

/// The document edge allowance bounds one edit's fan-out. The ordinary
/// version, node and edge limits apply to the resulting writes as well.
pub(crate) fn affected(
    g: &Graph,
    mention: NodeId,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<NodeId>, Error> {
    let limit = g.scope_budgets().map_err(Error::Sequence)?.max_edges;
    let roles = [HOLDER, TARGET].map(|name| g.types.get(name));
    if roles == [None, None] {
        return Ok(vec![]);
    }
    let budget = || Error::Sequence(StateError::Budget("binding readiness"));
    let mut charged = *costs;
    let reserve = |costs: &mut crate::compose::StepCosts, nodes_read, held| {
        costs
            .reserve_within(limits, crate::cycle::Physical { nodes_read, held })
            .then_some(())
            .ok_or_else(budget)
    };
    let mut requests = Vec::new();
    // A single scan for both roles. Charge even a miss. Only the
    // matching incidence list enters scratch or the logical fan-out.
    for source in g.incoming_visits(mention, roles) {
        if cancel() {
            return Err(Error::Cancelled);
        }
        let keep = source.is_some();
        let held = requests.len() + usize::from(keep);
        if held > limit {
            return Err(Error::Sequence(StateError::Budget("binding wake")));
        }
        reserve(&mut charged, 1, held as u64)?;
        if let Some(source) = source {
            requests.push(source);
        }
    }
    let count = requests.len() as u64;
    requests.sort_unstable();
    requests.dedup();
    let mut fields = 0;
    let mut live = 0;
    for i in 0..requests.len() {
        let n = requests[i];
        let previous = fields;
        let b = inspect(g, n, |keep| {
            if cancel() {
                return Err(Error::Cancelled);
            }
            fields += u64::from(keep);
            reserve(&mut charged, 1, count + fields)
        })?
        .ok_or(Error::Incomplete)?;
        if ended(g, &b, || {
            if cancel() {
                return Err(Error::Cancelled);
            }
            reserve(&mut charged, 1, count + fields)
        })? {
            continue;
        }
        requests[live] = n;
        live += 1;
        let retained = count + fields - previous;
        for owner in [b.holder, b.target] {
            use crate::cycle::selection::names::IDENTITY;
            let revised = u64::from(owner == mention);
            let mut history = revised;
            if let Some(r) = g.types.get(crate::effects::state::names::STATE_OF) {
                for source in g.incoming_visits(owner, [Some(r)]) {
                    if cancel() {
                        return Err(Error::Cancelled);
                    }
                    history += u64::from(source.is_some());
                    reserve(&mut charged, 1, retained + 3 * history)?;
                }
            }
            // The pending edit adds one revision and one candidate.
            let mut candidates = revised;
            reserve(&mut charged, 2 * revised, retained + 3 * history)?;
            if let Some(id) = g.types.get(IDENTITY) {
                for e in g.relation_visits(owner, [Some(id)]) {
                    if cancel() {
                        return Err(Error::Cancelled);
                    }
                    reserve(&mut charged, 1, retained)?;
                    let Some(e) = e else {
                        continue;
                    };
                    for candidate in g.relation_visits(e.dst, [Some(id)]) {
                        if cancel() {
                            return Err(Error::Cancelled);
                        }
                        candidates += u64::from(candidate.is_some());
                        reserve(&mut charged, 1, retained + 2 * candidates)?;
                    }
                }
            }
        }
    }
    requests.truncate(live);
    // Release space for ended requests. The reservation above already
    // allows the original vector plus one id per request field.
    *costs = charged;
    Ok(requests.into_boxed_slice().into_vec())
}

pub(crate) fn resume(
    g: &mut Graph,
    mention: NodeId,
    requests: Vec<NodeId>,
    max: usize,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
    cancel: &dyn Fn() -> bool,
) -> Result<(), Error> {
    if cancel() {
        return Err(Error::Cancelled);
    }
    if requests.is_empty() {
        identity::retire_pending(g, mention, PendingRole::Binding).map_err(Error::Sequence)?;
        return Ok(());
    }
    let rev = identity::revision(g, mention)
        .map_err(Error::IdentityRead)?
        .ok_or(Error::Incomplete)?;
    let held = requests.len() as u64;
    for n in requests {
        if cancel() {
            return Err(Error::Cancelled);
        }
        let mut retained = held;
        let mut visit = |keep: bool| {
            if cancel() {
                return Err(Error::Cancelled);
            }
            retained += u64::from(keep);
            costs
                .reserve_within(
                    limits,
                    crate::cycle::Physical {
                        nodes_read: 1,
                        held: retained,
                    },
                )
                .then_some(())
                .ok_or(Error::Sequence(StateError::Budget("binding readiness")))
        };
        let b = inspect(g, n, &mut visit)?.ok_or(Error::Incomplete)?;
        if b.checks.contains(&rev) || ended(g, &b, || visit(false))? {
            continue;
        }
        costs.applications += 1;
        costs.work += 1;
        let from = Place::Node(n);
        let check = edge(from.clone(), CHECK, Place::Node(rev));
        use super::referents::{recorded, Referred};
        use crate::cycle::selection::EligibilityError;

        let mut current = |owner| {
            recorded(g, owner, &mut |node, memo| {
                if cancel() {
                    return Err(EligibilityError::Cancelled);
                }
                // The role list remains live alongside the walk's memo.
                // Refuse even a leaf before examining its history.
                let remaining = limits.max_nodes_read.saturating_sub(costs.nodes_read_bound);
                if remaining == 0 || retained + memo > limits.max_held {
                    return Err(EligibilityError::Budget);
                }
                let mut history = 0u64;
                let mut visits = 0;
                for matches in identity::dependency_history(g, node) {
                    if cancel() {
                        return Err(EligibilityError::Cancelled);
                    }
                    visits += 1;
                    history += u64::from(matches);
                    if retained + memo + 3 * history > limits.max_held || visits >= remaining {
                        return Err(EligibilityError::Budget);
                    }
                }
                let reads = crate::cycle::Physical {
                    nodes_read: 1 + visits,
                    held: retained + memo + 3 * history,
                };
                costs
                    .reserve_within(limits, reads)
                    .then_some(())
                    .ok_or(EligibilityError::Budget)
            })?
            .ok_or(Error::Incomplete)
        };
        let (holder, target) = match (current(b.holder)?, current(b.target)?) {
            (Referred::One(Place::Node(h)), Referred::One(Place::Node(t))) => (h, t),
            (Referred::Several, _) | (_, Referred::Several) => {
                apply_writes(g, None, &[check])?;
                continue;
            }
            _ => return Err(Error::Incomplete),
        };
        let previous = b
            .effect
            .map(
                |v| match links(g, v, crate::effects::state::names::STATE_OF).as_slice() {
                    [h] => Ok(*h),
                    _ => Err(Error::Incomplete),
                },
            )
            .transpose()?;
        let moved = previous.filter(|old| *old != holder);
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
        // Changing a holder also requires withdrawing the old assertion.
        // Plan both versions before applying either.
        if let Some(old) = moved {
            retained += reserve(g, old, retained, limits, costs, cancel)?;
            writes = view.plan_clear(old, b.class, at(0))?;
            writes.push(edge(from.clone(), WITHDRAWN, Place::New(0)));
        }
        reserve(g, holder, retained, limits, costs, cancel)?;
        // A return to a previous holder can restate its own withdrawal at
        // the observation tick. A different operation's head never qualifies.
        let returning = moved.is_some()
            && matches!(
                links(g,holder,&super::relation(b.class)).as_slice(),
                [v] if b.withdrawals.contains(v)
            );
        let new = versions::nodes_added(&writes);
        writes.extend(view.plan_binding(
            Place::Node(holder),
            Some(holder),
            b.class,
            Place::Node(target),
            Retain::Span {
                max,
                pins: &Pins::default(),
                restate: previous == Some(holder) || returning,
            },
            at(new),
        )?);
        writes.push(check);
        effect(
            &mut writes,
            from,
            new,
            [Place::Node(b.holder), Place::Node(b.target)],
        );
        if cancel() {
            return Err(Error::Cancelled);
        }
        apply_writes(g, None, &writes)?;
        let effects = 1 + u64::from(moved.is_some());
        costs.applications += effects;
        costs.work += effects;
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
        for source in g.incoming_visits(holder, [Some(r)]) {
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
            state += u64::from(source.is_some());
        }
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
