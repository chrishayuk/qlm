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
const HOLDER: &str = "slot.binding.holder";
const TARGET: &str = "slot.binding.target";
const OBSERVED: &str = "slot.binding.end";
const CLASS: &str = "slot.binding.class";
const TICK: &str = "slot.binding.tick";
const CHECK: &str = "slot.binding.checked";
const WITHDRAWN: &str = "slot.binding.withdrawn";
const DONE: &str = "slot.binding.effect";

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
) {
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
fn links(g: &Graph, n: NodeId, rel: &str) -> Vec<NodeId> {
    g.types
        .get(rel)
        .into_iter()
        .flat_map(|r| g.edges(n, r))
        .map(|e| e.dst)
        .collect()
}

/// Inspect an event. Other nodes have no binding request.
pub fn binding(g: &Graph, n: NodeId) -> Result<Option<BindingRequest>, Error> {
    if g.kind(n) != Some(NodeKind::Event) || !g.provenance(n).is_some_and(|p| p.op == REQUEST) {
        return Ok(None);
    }
    let one = |name| match links(g, n, name).as_slice() {
        [t] if g.kind(*t) == Some(NodeKind::Token) => Ok(*t),
        _ => Err(Error::Incomplete),
    };
    let number = |name| match g.types.get(name).and_then(|ty| g.attr(n, ty)) {
        Some(Value::Int(v)) => u64::try_from(v).map_err(|_| Error::Incomplete),
        _ => Err(Error::Incomplete),
    };
    let effects = links(g, n, DONE);
    if effects.iter().any(|v| !versions::is_version(g, *v)) {
        return Err(Error::Incomplete);
    }
    let effect = effects.last().copied();
    Ok(Some(BindingRequest {
        node: n,
        holder: one(HOLDER)?,
        target: one(TARGET)?,
        end: one(OBSERVED)?,
        class: number(CLASS)?.try_into().map_err(|_| Error::Incomplete)?,
        tick: number(TICK)?,
        checks: links(g, n, CHECK),
        effect,
        effects,
        withdrawals: links(g, n, WITHDRAWN),
    }))
}

// Only directed request fields participate in the working set. An
// unrelated edge has no bearing on either admission or logical work.
fn request_fields(g: &Graph, n: NodeId) -> u64 {
    [HOLDER, TARGET, OBSERVED, CHECK, DONE, WITHDRAWN]
        .iter()
        .map(|rel| links(g, n, rel).len() as u64)
        .sum()
}

fn sole(g: &Graph, n: NodeId) -> Result<Option<NodeId>, Error> {
    let candidates = identity::candidates(g, n).map_err(|_| Error::Incomplete)?;
    match candidates.as_slice() {
        [c] if g.kind(c.node) == Some(NodeKind::Entity) => Ok(Some(c.node)),
        [_, _, ..] => Ok(None),
        _ => Err(Error::Incomplete),
    }
}

/// The document edge allowance bounds one edit's fan-out. The ordinary
/// version, node and edge limits apply to the resulting writes as well.
pub(crate) fn affected(
    g: &Graph,
    mention: NodeId,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
) -> Result<Vec<NodeId>, Error> {
    let limit = g.scope_budgets().map_err(Error::Sequence)?.max_edges;
    let mut requests = std::collections::BTreeSet::new();
    for name in [HOLDER, TARGET] {
        if let Some(r) = g.types.get(name) {
            for n in g.incoming(mention, r) {
                // A request remains live while it supplies the current head.
                // A subsequent independent write ends that demand.
                if links(g, n, DONE)
                    .last()
                    .is_none_or(|v| versions::is_current(g, *v))
                {
                    requests.insert(n);
                }
                if requests.len() > limit {
                    return Err(Error::Sequence(StateError::Budget("binding wake")));
                }
            }
        }
    }
    if requests.is_empty() {
        return Ok(vec![]);
    }
    // Each check follows one operation and its two role links. Reserve
    // the fan-out and retained check history before any effect can commit.
    let count = requests.len() as u64;
    let held = count + requests.iter().map(|n| request_fields(g, *n)).sum::<u64>();
    if !costs.reserve(
        limits,
        crate::cycle::Physical {
            nodes_read: 3 * count,
            held,
        },
    ) {
        return Err(Error::Sequence(StateError::Budget("binding readiness")));
    }
    Ok(requests.into_iter().collect())
}

pub(crate) fn resume(
    g: &mut Graph,
    mention: NodeId,
    requests: Vec<NodeId>,
    max: usize,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
) -> Result<(), Error> {
    if requests.is_empty() {
        return Ok(());
    }
    let rev = identity::revision(g, mention)
        .map_err(|_| Error::Incomplete)?
        .ok_or(Error::Incomplete)?;
    let held = requests.len() as u64;
    for n in requests {
        let b = binding(g, n)?.ok_or(Error::Incomplete)?;
        if b.checks.contains(&rev) || b.effect.is_some_and(|v| !versions::is_current(g, v)) {
            continue;
        }
        costs.applications += 1;
        costs.work += 1;
        let from = Place::Node(n);
        let check = edge(from.clone(), CHECK, Place::Node(rev));
        let (Some(holder), Some(target)) = (sole(g, b.holder)?, sole(g, b.target)?) else {
            apply_writes(g, None, &[check])?;
            continue;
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
        let mut retained = held + request_fields(g, n);
        // Changing a holder also requires withdrawing the old assertion.
        // Plan both versions before applying either.
        if let Some(old) = moved {
            retained += reserve(g, old, retained, limits, costs)?;
            writes = view.plan_clear(old, b.class, at(0))?;
            writes.push(edge(from.clone(), WITHDRAWN, Place::New(0)));
        }
        reserve(g, holder, retained, limits, costs)?;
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
        writes.push(edge(from, DONE, Place::New(new)));
        writes.push(edge(Place::New(new), DERIVED_FROM, Place::Node(n)));
        for role in [b.holder, b.target] {
            let pin = identity::revision(g, role)
                .map_err(|_| Error::Incomplete)?
                .ok_or(Error::Incomplete)?;
            writes.push(edge(
                Place::New(new),
                identity::IDENTITY_USE,
                Place::Node(role),
            ));
            writes.push(edge(Place::New(new), DERIVED_FROM, Place::Node(pin)));
        }
        apply_writes(g, None, &writes)?;
        let effects = 1 + u64::from(moved.is_some());
        costs.applications += effects;
        costs.work += effects;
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
) -> Result<u64, Error> {
    let state = g
        .types
        .get(crate::effects::state::names::STATE_OF)
        .map_or(0, |r| g.incoming(holder, r).len()) as u64;
    // Each state version may lead to a value. Count both endpoints.
    let footprint = 2 + 2 * state;
    if !costs.reserve(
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
mod tests {
    use super::*;
    use crate::compose::{StepCosts, StepLimits};
    use qlm_wgraph::{Predict, StateBudgets};

    #[test]
    fn duplicate_notification_is_inert_and_stale_heads_cannot_feed_reads() {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 64,
            max_edges: 128,
            max_dense_values: 0,
        });
        versions::declare_relations(&mut g, &[versions::Declared::SlotClasses(2)]);
        for w in [0, 1, 3] {
            g.add(w);
        }
        let [h, t, end] = g.token_nodes() else {
            panic!()
        };
        let (h, t, end) = (*h, *t, *end);
        let identify = |mention, to| GraphWrite::Identity {
            mention: Place::Node(mention),
            candidates: vec![(Place::Node(to), 1., identity::IdentityReason::Lexical)],
        };
        let mut entities = Vec::new();
        for i in 0..2 {
            entities.push(GraphWrite::Node {
                kind: NodeKind::Entity,
                provenance: Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: TRANSITION.into(),
                },
            });
            entities.push(GraphWrite::Attr {
                at: Place::New(i),
                name: crate::cycle::ENTITY_WORD.into(),
                value: Value::int(i as u32),
            });
        }
        let holder = g.len();
        apply_writes(&mut g, None, &entities).unwrap();
        let mut list = vec![identify(h, holder), identify(t, holder + 1)];
        request(
            &mut list,
            Place::Node(h),
            Place::Node(t),
            Place::Node(end),
            1,
            1,
        );
        apply_writes(&mut g, None, &list).unwrap();
        let limits = StepLimits {
            max_nodes_read: 64,
            max_held: 128,
        };
        let mut costs = StepCosts::default();
        let ids = affected(&g, h, limits, &mut costs).unwrap();
        assert_eq!(ids.len(), 1);
        let op = ids[0];
        let wake = |g: &mut Graph, costs: &mut StepCosts| {
            resume(g, h, ids.clone(), 4, limits, costs).unwrap()
        };
        wake(&mut g, &mut costs);
        let first = binding(&g, op).unwrap().unwrap();
        assert_eq!(first.effects.len(), 1);
        let initial = (g.mutation_revision(), costs);
        wake(&mut g, &mut costs);
        assert_eq!((g.mutation_revision(), costs), initial);
        assert_eq!(binding(&g, op).unwrap().unwrap(), first);
        assert_eq!(SlotView::of(&g).timed_values(0).unwrap(), vec![(1, 1)]);
        apply_writes(&mut g, None, &[identify(h, holder)]).unwrap();
        assert_eq!(SlotView::of(&g).timed_values(0), Err(Error::Dependency));
        let exhausted = StepLimits {
            max_nodes_read: 0,
            max_held: 128,
        };
        let before = g.mutation_revision();
        let mut scratch = costs;
        assert!(matches!(
            resume(&mut g, h, ids.clone(), 4, exhausted, &mut scratch),
            Err(Error::Sequence(StateError::Budget("binding effect")))
        ));
        assert_eq!(g.mutation_revision(), before);
        wake(&mut g, &mut costs);
        assert_eq!(binding(&g, op).unwrap().unwrap().effects.len(), 2);
        assert_eq!(SlotView::of(&g).timed_values(0).unwrap(), vec![(1, 1)]);
    }
}
