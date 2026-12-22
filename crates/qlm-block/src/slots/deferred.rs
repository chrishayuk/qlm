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
        .map(|rel| targets(g, n, rel).count() as u64)
        .sum()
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
    // Read only the reverse index to size the buffer. Both roles count
    // against peak storage even when they name the same operation.
    let incoming = || {
        [HOLDER, TARGET]
            .into_iter()
            .filter_map(|name| g.types.get(name))
            .flat_map(|r| g.incoming_sources(mention, r))
    };
    let budget = || Error::Sequence(StateError::Budget("binding readiness"));
    let mut count = 0u64;
    for _ in incoming() {
        if cancel() {
            return Err(Error::Cancelled);
        }
        count += 1;
        if count > limit as u64 {
            return Err(Error::Sequence(StateError::Budget("binding wake")));
        }
        if count > limits.max_nodes_read.saturating_sub(costs.nodes_read_bound)
            || count > limits.max_held
        {
            return Err(budget());
        }
    }
    if count == 0 {
        return Ok(vec![]);
    }
    let mut charged = *costs;
    let reserve = |costs: &mut crate::compose::StepCosts, nodes_read, held| {
        costs
            .reserve_within(limits, crate::cycle::Physical { nodes_read, held })
            .then_some(())
            .ok_or_else(budget)
    };
    // Admission precedes allocation and follows every incident request,
    // including those whose execution has ended. A live request also
    // needs room for its entire recorded history during resume.
    reserve(&mut charged, count, count)?;
    let mut requests = Vec::with_capacity(count as usize);
    requests.extend(incoming());
    requests.sort_unstable();
    requests.dedup();
    let mut fields = 0;
    for &n in &requests {
        if cancel() {
            return Err(Error::Cancelled);
        }
        fields += request_fields(g, n);
        if fields > limits.max_held - count
            || fields
                > limits
                    .max_nodes_read
                    .saturating_sub(charged.nodes_read_bound)
        {
            return Err(budget());
        }
    }
    reserve(&mut charged, fields, count + fields)?;
    requests.retain(|&n| {
        targets(g, n, DONE)
            .next_back()
            .is_none_or(|v| versions::is_current(g, v))
    });
    // Include the live roles' history and candidate fan-out before
    // repointing. A changed mention adds a revision and one candidate.
    // A chain walk holds members, visited ids and the current subset.
    // Candidate decoding can hold both links and decoded candidates.
    for &n in &requests {
        let retained = count + request_fields(g, n);
        for owner in targets(g, n, HOLDER).chain(targets(g, n, TARGET)) {
            if cancel() {
                return Err(Error::Cancelled);
            }
            use crate::cycle::selection::names::IDENTITY;
            let revised = u64::from(owner == mention);
            let mut history = revised;
            if let Some(r) = g.types.get(crate::effects::state::names::STATE_OF) {
                for _ in g.incoming_sources(owner, r) {
                    if cancel() {
                        return Err(Error::Cancelled);
                    }
                    history += 1;
                    if history > limits.max_held {
                        return Err(budget());
                    }
                }
            }
            let mut candidates = revised;
            for _ in targets(g, owner, IDENTITY).flat_map(|r| targets(g, r, IDENTITY)) {
                if cancel() {
                    return Err(Error::Cancelled);
                }
                candidates += 1;
                if candidates > limits.max_held {
                    return Err(budget());
                }
            }
            reserve(
                &mut charged,
                history + candidates,
                retained + (3 * history).max(2 * candidates),
            )?;
        }
    }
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
        let b = binding(g, n)?.ok_or(Error::Incomplete)?;
        if b.checks.contains(&rev) || b.effect.is_some_and(|v| !versions::is_current(g, v)) {
            continue;
        }
        costs.applications += 1;
        costs.work += 1;
        let from = Place::Node(n);
        let check = edge(from.clone(), CHECK, Place::Node(rev));
        use super::referents::{recorded, Referred};
        let current = |owner| recorded(g, owner)?.ok_or(Error::Incomplete);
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
) -> Result<u64, Error> {
    let state = g
        .types
        .get(crate::effects::state::names::STATE_OF)
        .map_or(0, |r| g.incoming_sources(holder, r).count()) as u64;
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
mod tests {
    use super::*;
    use crate::compose::{StepCosts, StepLimits};
    use qlm_wgraph::{Predict, StateBudgets};

    fn identify(mention: NodeId, to: NodeId) -> GraphWrite {
        GraphWrite::Identity {
            mention: Place::Node(mention),
            candidates: vec![(Place::Node(to), 1., identity::IdentityReason::Lexical)],
        }
    }

    fn waiting() -> (Graph, [NodeId; 3], NodeId) {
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
        (g, [h, t, end], holder)
    }

    #[test]
    fn stale_endpoint_is_refused_before_either_binding_write() {
        use super::super::referents::Referents;
        use crate::cycle::construct::IdentityPolicy;
        let policy = IdentityPolicy {
            lexical: 1.,
            introduced: 1.,
            introduced_beside: 0.,
            max_candidates: 2,
            max_assignments: 2,
        };
        let (base, [h, t, _], holder) = waiting();
        let limits = StepLimits {
            max_nodes_read: 128,
            max_held: 128,
        };
        for (owner, entity) in [(h, holder), (t, holder + 1)] {
            // Both identities still name one Entity, but that Entity
            // depends on a revision superseded by an equal restatement.
            let mut g = base.clone();
            let old = identity::revision(&g, h).unwrap().unwrap();
            apply_writes(&mut g, None, &[identify(h, holder)]).unwrap();
            let rel = g.types.id(DERIVED_FROM);
            g.add_edge(entity, rel, old, 1.).unwrap();
            assert!(!crate::cycle::selection::is_eligible(&g, entity).unwrap());
            let before = g.mutation_revision();
            let mut writes = vec![];
            let immediate = Referents::new(&g, &policy).of(
                &mut writes,
                u32::from(owner == t),
                Some(Place::Node(owner)),
                &Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: TRANSITION.into(),
                },
            );
            assert_eq!(immediate, Err(Error::Dependency));
            assert!(writes.is_empty());
            let mut costs = StepCosts::default();
            let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
            assert_eq!(ids.len(), 1);
            let op = ids[0];
            let delayed = resume(&mut g, h, ids, 4, limits, &mut costs, &|| false);
            assert_eq!(delayed, Err(Error::Dependency));
            assert_eq!(before, g.mutation_revision());
            let request = binding(&g, op).unwrap().unwrap();
            assert!(request.checks.is_empty() && request.effects.is_empty());
        }
    }

    #[test]
    fn duplicate_notification_is_inert_and_stale_heads_cannot_feed_reads() {
        let (mut g, [h, t, end], holder) = waiting();
        let limits = StepLimits {
            max_nodes_read: 64,
            max_held: 128,
        };
        let mut costs = StepCosts::default();
        let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
        assert_eq!(ids.len(), 1);
        // Recheck the admission boundary with an already charged history.
        // A single request needs its two roles, revisions and candidates.
        let exact = costs.nodes_read_bound;
        assert_eq!(exact, 1 + 3 + (2 + 2) + (1 + 1));
        for remaining in [exact - 1, exact] {
            let mut audit = StepCosts {
                nodes_read_bound: 1000,
                ..StepCosts::default()
            };
            let ceiling = StepLimits {
                max_nodes_read: 1000 + remaining,
                ..limits
            };
            let ready = affected(&g, h, ceiling, &mut audit, &|| false);
            if remaining < exact {
                assert!(matches!(
                    ready,
                    Err(Error::Sequence(StateError::Budget("binding readiness")))
                ));
                assert_eq!(audit.nodes_read_bound, 1000);
                assert_eq!(audit.held_bound_peak, 0);
            } else {
                assert_eq!(ready.unwrap(), ids);
                assert_eq!(audit.nodes_read_bound, 1000 + exact);
            }
        }
        let op = ids[0];
        let wake = |g: &mut Graph, costs: &mut StepCosts| {
            resume(g, h, ids.clone(), 4, limits, costs, &|| false).unwrap()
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
        assert!(SlotView::of(&g).timed_values(0).unwrap().is_empty());
        // A stale class must not poison a live sibling or remain a hop
        // in ordinary ranking. Keep its historical effect readable.
        let mut sibling = g.clone();
        versions::commit_binding(
            &mut sibling,
            super::super::Binding {
                source: holder,
                class: 0,
                target: holder + 1,
                revision: 2,
            },
            4,
        )
        .unwrap();
        let view = SlotView::of(&sibling);
        let cfg = super::super::SlotConfig {
            slot_of: vec![0, 1],
            value: vec![true, true],
            addressable: vec![true, true],
            recency: 0.5,
            rho: 0.5,
            carry: false,
            consume: false,
        };
        assert_eq!(view.timed_values(0).unwrap(), [(1, 2)]);
        let paths = view.paths_from(holder, &cfg, &[], 4).unwrap();
        assert_eq!(paths.len(), 1);
        assert_ne!(paths[0].first.relation_node(), first.effect);
        assert_eq!(paths[0].destination(), holder + 1);
        assert!(view.held(first.effect.unwrap()).unwrap().is_some());
        let exhausted = StepLimits {
            max_nodes_read: 0,
            max_held: 128,
        };
        let before = g.mutation_revision();
        let mut scratch = costs;
        assert!(matches!(
            resume(&mut g, h, ids.clone(), 4, exhausted, &mut scratch, &|| {
                false
            }),
            Err(Error::Sequence(StateError::Budget("binding effect")))
        ));
        assert_eq!(g.mutation_revision(), before);
        wake(&mut g, &mut costs);
        assert_eq!(binding(&g, op).unwrap().unwrap().effects.len(), 2);
        assert_eq!(SlotView::of(&g).timed_values(0).unwrap(), vec![(1, 1)]);

        // Supersede that operation. Further events can refer back to
        // historical versions without giving them any execution demand.
        let clear = SlotView::of(&g)
            .plan_clear(
                holder,
                1,
                BindingWrite {
                    revision: 2,
                    new: 0,
                    observed_at: Some(Place::Node(end)),
                    provenance: Provenance {
                        mode: Mode::Observed,
                        op: TRANSITION.into(),
                        by: None,
                    },
                },
            )
            .unwrap();
        apply_writes(&mut g, None, &clear).unwrap();
        for tick in 3..19 {
            let mut past = vec![];
            request(
                &mut past,
                Place::Node(h),
                Place::Node(t),
                Place::Node(end),
                1,
                tick,
            );
            past.push(edge(
                Place::New(0),
                DONE,
                Place::Node(first.effect.unwrap()),
            ));
            apply_writes(&mut g, None, &past).unwrap();
        }
        let original = g.mutation_revision();
        let mut audit = StepCosts::default();
        for (max_nodes_read, max_held) in [(16, 256), (128, 16), (128, 87), (70, 256), (87, 256)] {
            let tight = StepLimits {
                max_nodes_read,
                max_held,
            };
            assert!(matches!(
                affected(&g, h, tight, &mut audit, &|| false),
                Err(Error::Sequence(StateError::Budget("binding readiness")))
            ));
            assert_eq!(audit, StepCosts::default());
        }
        let ample = StepLimits {
            max_nodes_read: 128,
            max_held: 128,
        };
        assert!(affected(&g, h, ample, &mut audit, &|| false)
            .unwrap()
            .is_empty());
        // 17 incident edges plus 7 original and 16*4 historical fields.
        assert_eq!((audit.nodes_read_bound, audit.held_bound_peak), (88, 88));
        assert_eq!((audit.work, audit.applications), (0, 0));
        assert_eq!(g.mutation_revision(), original);
    }
}
