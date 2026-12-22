//! Independent readiness, guarded writes, cancellation and admission.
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
        for trigger in [h, t] {
            let mut costs = StepCosts::default();
            let ids = affected(&g, trigger, limits, &mut costs, &|| false).unwrap();
            assert_eq!(ids.len(), 1);
            let op = ids[0];
            let delayed = resume(&mut g, trigger, ids, 4, limits, &mut costs, &|| false);
            assert_eq!(delayed, Err(Error::Dependency));
            assert_eq!(before, g.mutation_revision());
            let request = binding(&g, op).unwrap().unwrap();
            assert!(request.checks.is_empty() && request.effects.is_empty());
        }
    }
}

#[test]
fn a_pin_and_owner_charge_the_same_history_before_use() {
    let (mut g, [h, t, _], holder) = waiting();
    apply_writes(&mut g, None, &[identify(t, holder + 1)]).unwrap();
    let pin = identity::revision(&g, t).unwrap().unwrap();
    let use_of = g.types.id(identity::IDENTITY_USE);
    let derived = g.types.id(DERIVED_FROM);
    g.add_edge(holder, use_of, t, 1.).unwrap();
    g.add_edge(holder, derived, pin, 1.).unwrap();
    assert_eq!(
        identity::dependency_history(&g, t).filter(|v| *v).count(),
        2
    );
    assert_eq!(
        identity::dependency_history(&g, pin).filter(|v| *v).count(),
        2
    );
    let limits = StepLimits {
        max_nodes_read: 64,
        max_held: 128,
    };
    let mut costs = StepCosts::default();
    let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
    let mut exact = costs;
    resume(
        &mut g.clone(),
        h,
        ids.clone(),
        4,
        limits,
        &mut exact,
        &|| false,
    )
    .unwrap();
    // Three role links, two extra incoming misses for each owner scan,
    // and one missed reverse entry before planning. The rest are the
    // holder, owner with two revisions, pin with two revisions,
    // resolved candidate, target and the two effect endpoints.
    assert_eq!(
        exact.nodes_read_bound - costs.nodes_read_bound,
        11 + 3 + 2 * 2 + 1
    );
    let before = g.mutation_revision();
    for held in [false, true] {
        let limit = if held {
            StepLimits {
                max_held: exact.held_bound_peak - 1,
                ..limits
            }
        } else {
            StepLimits {
                max_nodes_read: costs.nodes_read_bound + 6,
                ..limits
            }
        };
        let mut scratch = costs;
        assert_eq!(
            resume(&mut g, h, ids.clone(), 4, limit, &mut scratch, &|| false),
            Err(Error::Sequence(StateError::Budget("binding dependencies")))
        );
        assert_eq!(before, g.mutation_revision());
    }
    let mut scratch = costs;
    let stops = std::cell::Cell::new(0);
    assert_eq!(
        resume(&mut g, h, ids, 4, limits, &mut scratch, &|| {
            stops.set(stops.get() + 1);
            stops.get() == 8
        }),
        Err(Error::Cancelled)
    );
    assert_eq!(before, g.mutation_revision());
}

#[test]
fn a_shared_dependency_charges_each_use_before_writing() {
    let (mut g, [h, _, _], holder) = waiting();
    let rel = g.types.id(DERIVED_FROM);
    // A current leaf is required by both distinct endpoints.
    let leaf = g
        .add_node(
            NodeKind::Entity,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: TRANSITION.into(),
            },
        )
        .unwrap();
    for entity in [holder, holder + 1] {
        g.add_edge(entity, rel, leaf, 1.).unwrap();
    }
    let mut costs = StepCosts::default();
    let limits = StepLimits {
        max_nodes_read: 64,
        max_held: 128,
    };
    let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
    let mut exact = costs;
    resume(
        &mut g.clone(),
        h,
        ids.clone(),
        4,
        limits,
        &mut exact,
        &|| false,
    )
    .unwrap();
    // Two endpoints, two leaf inspections, two for effect planning,
    // three role links and one missed reverse entry.
    assert_eq!(exact.nodes_read_bound - costs.nodes_read_bound, 6 + 3 + 1);
    let before = g.mutation_revision();
    for i in 3..7 {
        let short = StepLimits {
            max_nodes_read: costs.nodes_read_bound + i,
            ..limits
        };
        let mut scratch = costs;
        assert_eq!(
            resume(&mut g, h, ids.clone(), 4, short, &mut scratch, &|| false),
            Err(Error::Sequence(StateError::Budget("binding dependencies")))
        );
        assert_eq!(g.mutation_revision(), before);
    }
    let tight = StepLimits {
        max_nodes_read: exact.nodes_read_bound,
        ..limits
    };
    resume(&mut g, h, ids, 4, tight, &mut costs, &|| false).unwrap();
    assert_eq!(costs, exact);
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
    // Two incoming, three request fields and two pending edit allowances.
    // Each owner has two incoming, one head and two revision links.
    let exact = costs.nodes_read_bound;
    assert_eq!(exact, 2 + 3 + 2 + 2 * (2 + 1 + 2));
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
    let (revision, mut inspected) = initial;
    inspected.nodes_read_bound += 5;
    assert_eq!((g.mutation_revision(), costs), (revision, inspected));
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
    let before = g.mutation_revision();
    // Keep the zero-budget rejection. The dependencies now refuse
    // before effect planning. Also reach the latter with exactly one
    // fewer read than a successful replacement needs.
    let mut exact = costs;
    wake(&mut g.clone(), &mut exact);
    for (ceiling, stage) in [
        (0, "binding readiness"),
        (exact.nodes_read_bound - 1, "binding effect"),
    ] {
        let exhausted = StepLimits {
            max_nodes_read: ceiling,
            max_held: 128,
        };
        let mut scratch = costs;
        assert_eq!(
            resume(&mut g, h, ids.clone(), 4, exhausted, &mut scratch, &|| {
                false
            }),
            Err(Error::Sequence(StateError::Budget(stage)))
        );
        assert_eq!(g.mutation_revision(), before);
    }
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
    for (max_nodes_read, max_held) in [
        (16, 256),
        (128, 16),
        (128, 87),
        (70, 256),
        (87, 256),
        (125, 256),
        (126, 87),
    ] {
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
        max_nodes_read: 126,
        max_held: 128,
    };
    assert!(affected(&g, h, ample, &mut audit, &|| false)
        .unwrap()
        .is_empty());
    // 17 incident edges plus 7 original and 16*4 historical fields.
    // The other incoming and successor visits cost 38 reads, no extra ids.
    assert_eq!((audit.nodes_read_bound, audit.held_bound_peak), (126, 88));
    assert_eq!((audit.work, audit.applications), (0, 0));
    assert_eq!(g.mutation_revision(), original);
}

// Intern both request roles, then place misses at the destination or
// elsewhere. Only an incident request occupies scratch or enters the result.
#[test]
fn misses_cost_reads_at_the_visited_endpoint_only() {
    let (mut g, [h, t, end], source) = waiting();
    let unrelated = g.types.id("unrelated");
    let query = source + 1;
    let limits = StepLimits {
        max_nodes_read: 256,
        max_held: 128,
    };
    let scan = |g: &Graph, limit| {
        let mut costs = StepCosts::default();
        let found = affected(
            g,
            query,
            StepLimits {
                max_nodes_read: limit,
                ..limits
            },
            &mut costs,
            &|| false,
        );
        (found, costs)
    };
    let (empty, base) = scan(&g, 256);
    assert!(empty.unwrap().is_empty());
    assert_eq!((base.nodes_read_bound, base.held_bound_peak), (1, 0));
    for _ in 0..32 {
        g.add_edge(source, unrelated, source, 1.).unwrap();
    }
    assert_eq!(scan(&g, 256), (Ok(vec![]), base));
    for _ in 0..32 {
        g.add_edge(source, unrelated, query, 1.).unwrap();
    }
    let rev = g.mutation_revision();
    let (none, physical) = scan(&g, 33);
    assert!(none.unwrap().is_empty());
    assert_eq!(
        (physical.nodes_read_bound, physical.held_bound_peak),
        (33, 0)
    );
    let refused = Err(Error::Sequence(StateError::Budget("binding readiness")));
    assert_eq!(scan(&g, 32), (refused.clone(), StepCosts::default()));
    let polls = std::cell::Cell::new(0);
    let mut audit = StepCosts::default();
    assert_eq!(
        affected(&g, query, limits, &mut audit, &|| {
            polls.set(polls.get() + 1);
            polls.get() == 17
        }),
        Err(Error::Cancelled)
    );
    assert_eq!(audit, StepCosts::default());
    assert_eq!(g.mutation_revision(), rev);
    // The final entry alone matches. Use a Token to exercise both
    // directed roles and a non-role edge on the request itself.
    let mut list = vec![];
    request(
        &mut list,
        Place::Node(end),
        Place::Node(t),
        Place::Node(h),
        1,
        2,
    );
    for _ in 0..32 {
        g.add_edge(source, unrelated, end, 1.).unwrap();
    }
    let op = g.len();
    apply_writes(&mut g, None, &list).unwrap();
    assert_eq!(
        g.incoming_visits(end, [g.types.get(HOLDER)]).last(),
        Some(Some(op))
    );
    let mut full = StepCosts::default();
    assert_eq!(
        affected(&g, end, limits, &mut full, &|| false).unwrap(),
        [op]
    );
    let event = binding(&g, op).unwrap();
    g.add_edge(op, unrelated, source, 1.).unwrap();
    assert_eq!(binding(&g, op).unwrap(), event);
    let rev = g.mutation_revision();
    let tight = StepLimits {
        max_nodes_read: full.nodes_read_bound,
        ..limits
    };
    assert_eq!(affected(&g, end, tight, &mut audit, &|| false), refused);
    assert_eq!(audit, StepCosts::default());
    assert_eq!(
        affected(&g, end, limits, &mut audit, &|| false).unwrap(),
        [op]
    );
    full.nodes_read_bound += 1;
    assert_eq!(audit, full);
    assert_eq!(g.mutation_revision(), rev);
}
