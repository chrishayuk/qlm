//! Independent readiness, guarded writes, cancellation and admission.
use super::*;
use crate::compose::{StepCosts, StepLimits};
use qlm_wgraph::{Predict, StateBudgets};

// A readiness notification without an edit has no new destination.
fn affected(
    g: &Graph,
    mention: NodeId,
    limits: StepLimits,
    costs: &mut StepCosts,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<NodeId>, Error> {
    super::affected(g, mention, None, limits, costs, cancel, &mut 0).map(|wake| wake.ids)
}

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
            let delayed = resume(&mut g, (trigger, None), ids, 4, limits, &mut costs, &|| {
                false
            });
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
    assert_eq!(identity::history(&g, t).unwrap().len(), 2);
    assert_eq!(identity::pin_owner(&g, pin).unwrap(), t);
    let limits = StepLimits {
        max_nodes_read: 160,
        max_held: 128,
    };
    let mut costs = StepCosts::default();
    let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
    let mut exact = costs;
    resume(
        &mut g.clone(),
        (h, None),
        ids.clone(),
        4,
        limits,
        &mut exact,
        &|| false,
    )
    .unwrap();
    // The verified trigger saves its five history visits. Resolving the
    // request as an input to the effect costs three visits. Require both
    // the old boundary and every point through the new one.
    const OLD_WAKE: u64 = 68;
    const WAKE: u64 = OLD_WAKE - 5 + 3;
    assert_eq!(exact.nodes_read_bound - costs.nodes_read_bound, WAKE);
    assert_eq!(
        (exact.nodes_read_bound, exact.held_bound_peak),
        (5 + WAKE, 10)
    );
    let mut at_limit = costs;
    resume(
        &mut g.clone(),
        (h, None),
        ids.clone(),
        4,
        StepLimits {
            max_nodes_read: 5 + WAKE,
            max_held: 10,
        },
        &mut at_limit,
        &|| false,
    )
    .unwrap();
    assert_eq!(at_limit, exact);
    for reads in WAKE + 1..=OLD_WAKE {
        let mut audit = costs;
        resume(
            &mut g.clone(),
            (h, None),
            ids.clone(),
            4,
            StepLimits {
                max_nodes_read: 5 + reads,
                max_held: 10,
            },
            &mut audit,
            &|| false,
        )
        .unwrap();
        assert_eq!(audit, exact);
    }
    let before = g.mutation_revision();
    for i in 0..WAKE {
        let mut scratch = costs;
        let value = resume(
            &mut g,
            (h, None),
            ids.clone(),
            4,
            StepLimits {
                max_nodes_read: costs.nodes_read_bound + i,
                ..limits
            },
            &mut scratch,
            &|| false,
        );
        assert!(matches!(value, Err(Error::Sequence(StateError::Budget(_)))));
        assert_eq!(g.mutation_revision(), before);
    }
    for held in [false, true] {
        let limit = if held {
            StepLimits {
                max_held: exact.held_bound_peak - 1,
                ..limits
            }
        } else {
            StepLimits {
                max_nodes_read: costs.nodes_read_bound + 9,
                ..limits
            }
        };
        let mut scratch = costs;
        assert_eq!(
            resume(
                &mut g,
                (h, None),
                ids.clone(),
                4,
                limit,
                &mut scratch,
                &|| false
            ),
            Err(Error::Sequence(StateError::Budget("binding dependencies")))
        );
        assert_eq!(before, g.mutation_revision());
    }
    let mut scratch = costs;
    let stops = std::cell::Cell::new(0);
    assert_eq!(
        resume(&mut g, (h, None), ids, 4, limits, &mut scratch, &|| {
            stops.set(stops.get() + 1);
            stops.get() == 17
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
        (h, None),
        ids.clone(),
        4,
        limits,
        &mut exact,
        &|| false,
    )
    .unwrap();
    // Five trigger reads, three role links, both endpoint histories
    // and leaf inspections, then three visits for the effect.
    assert_eq!(exact.nodes_read_bound - costs.nodes_read_bound, 23);
    let before = g.mutation_revision();
    for i in 0..23 {
        let short = StepLimits {
            max_nodes_read: costs.nodes_read_bound + i,
            ..limits
        };
        let mut scratch = costs;
        let error = resume(
            &mut g,
            (h, None),
            ids.clone(),
            4,
            short,
            &mut scratch,
            &|| false,
        );
        if (8..20).contains(&i) {
            assert_eq!(
                error,
                Err(Error::Sequence(StateError::Budget("binding dependencies")))
            );
        } else {
            assert!(matches!(error, Err(Error::Sequence(StateError::Budget(_)))));
        }
        assert_eq!(g.mutation_revision(), before);
    }
    let tight = StepLimits {
        max_nodes_read: exact.nodes_read_bound,
        ..limits
    };
    resume(&mut g, (h, None), ids, 4, tight, &mut costs, &|| false).unwrap();
    assert_eq!(costs, exact);
}

#[test]
fn duplicate_notification_is_inert_and_stale_heads_cannot_feed_reads() {
    let (mut g, [h, t, end], holder) = waiting();
    let limits = StepLimits {
        max_nodes_read: 256,
        max_held: 128,
    };
    let mut costs = StepCosts::default();
    let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
    assert_eq!(ids.len(), 1);
    // Recheck the admission boundary with an already charged history.
    // Two incoming and three request fields. Only a live demand
    // inspects either identity after the edit.
    let exact = costs.nodes_read_bound;
    assert_eq!(exact, 2 + 3);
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
        resume(g, (h, None), ids.clone(), 4, limits, costs, &|| false).unwrap()
    };
    wake(&mut g, &mut costs);
    let first = binding(&g, op).unwrap().unwrap();
    assert_eq!(first.effects.len(), 1);
    let initial = (g.mutation_revision(), costs);
    wake(&mut g, &mut costs);
    let (revision, mut inspected) = initial;
    // The single indexed owner link replaces seven physical arcs.
    assert_eq!(g.out_degree(first.effect.unwrap()), 7);
    inspected.nodes_read_bound += 3 + 5 + 1;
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
    // Keep the zero-budget rejection. Readiness refuses before
    // effect planning. Also reach the latter with exactly one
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
            resume(
                &mut g,
                (h, None),
                ids.clone(),
                4,
                exhausted,
                &mut scratch,
                &|| { false }
            ),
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
    // The earlier walk cost 143. Three holder checks read 7, 8 and
    // 7 arcs. They now inspect one link each. Check every shorter limit.
    let reads = 143 - (7 + 8 + 7) + 3;
    for (max_nodes_read, max_held) in (0..reads)
        .map(|r| (r, 256))
        .chain((0..94).map(|h| (143, h)))
    {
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
        max_nodes_read: reads,
        max_held: 94,
    };
    assert!(affected(&g, h, ample, &mut audit, &|| false)
        .unwrap()
        .is_empty());
    // 17 incident edges plus 7 original and 16*4 historical fields.
    // Another 33 visits include the successor and its holder links.
    // Three distinct owner queries, including both effects of the
    // original operation. No historical request becomes a new effect.
    assert_eq!((audit.nodes_read_bound, audit.held_bound_peak), (reads, 94));
    for extra in reads..=143 {
        let mut check = StepCosts::default();
        assert!(affected(
            &g,
            h,
            StepLimits {
                max_nodes_read: extra,
                ..ample
            },
            &mut check,
            &|| false
        )
        .unwrap()
        .is_empty());
        assert_eq!(check, audit);
    }
    assert_eq!((audit.work, audit.applications), (0, 0));
    assert_eq!(g.mutation_revision(), original);
}

mod admission;
mod coverage;

#[test]
fn dependency_resume() {
    use crate::dependency_panel::{probe, Rows};
    let run = |&(reads, held, cancel): &(u64, u64, bool)| -> std::result::Result<Rows, String> {
        let (mut g, [h, _, _], _) = waiting();
        let before = g.mutation_revision();
        let mut costs = StepCosts::default();
        let limits = StepLimits {
            max_nodes_read: reads,
            max_held: held,
        };
        let mut attempt = || {
            let ids = affected(&g, h, limits, &mut costs, &|| cancel)?;
            resume(&mut g, (h, None), ids, 4, limits, &mut costs, &|| cancel)
        };
        if let Err(e) = attempt() {
            assert_eq!(before, g.mutation_revision());
            assert!(SlotView::of(&g).timed_values(0).unwrap().is_empty());
            return Err(format!("{e:?}"));
        }
        let values = SlotView::of(&g).timed_values(0).unwrap();
        assert_eq!(values, vec![(1, 1)]);
        // Admission, trigger, fields, two independent endpoints, effect.
        // Peak includes the request, three fields and one candidate.
        assert_eq!(costs.nodes_read_bound, 5 + 3 + 3 + 2 * (3 + 1 + 1) + 3);
        assert_eq!(costs.held_bound_peak, 1 + 3 + 3);
        Ok((
            vec![costs.nodes_read_bound, costs.held_bound_peak],
            values
                .into_iter()
                .flat_map(|(w, t)| [u64::from(w), t])
                .collect(),
        ))
    };
    let b = (256, 128, false);
    probe("B1.2", "resume.reads", &b, [0, 255, 6], |x, v| x.0 = v, run);
    probe("B1.2", "resume.held", &b, [0, 127, 1], |x, v| x.1 = v, run);
    assert!(run(&(256, 128, true)).is_err());
}

#[test]
fn chain_invalidation_controls() {
    use crate::effects::state::names::VERSION_OF;
    let keeps = |w| wake::preserves_chain(&[w], &[91, 51, 41], 17);
    let slot = |n| edge(Place::Node(n), "slot/1", Place::New(0));
    assert!(keeps(slot(22)));
    for n in [17, 41, 51, 91] {
        assert!(!keeps(slot(n)));
    }
    let version = |n| edge(Place::New(0), VERSION_OF, Place::Node(n));
    assert!(keeps(version(18)));
    for n in [17, 41, 51, 91] {
        assert!(!keeps(version(n)));
    }
    for name in ["identity", "version_of", "derived_from", "arbitrary"] {
        assert!(!keeps(GraphWrite::RemoveEdges {
            from: Place::Node(22),
            relation: name.into()
        }));
        assert!(!keeps(edge(Place::Node(17), name, Place::New(0))));
    }
}

/// LI-15: a recorded refusal is read, held and paid for like any other field of its request, and an edit that adds
/// one leaves the mention's own history as it was.
#[test]
fn a_recorded_refusal_is_a_field_of_its_request() {
    let (mut g, [h, ..], holder) = waiting();
    let limits = StepLimits {
        max_nodes_read: 512,
        max_held: 128,
    };
    let inspected = |g: &Graph| {
        let mut costs = StepCosts::default();
        let ids = affected(g, h, limits, &mut costs, &|| false).unwrap();
        let b = binding(g, ids[0]).unwrap().unwrap();
        (b.fields(), costs, b)
    };
    let (fields, costs, b) = inspected(&g);
    let refusal = [refused_self(Place::Node(b.node), Place::Node(holder))];
    assert!(wake::preserves_chain(&refusal, &[holder], h));
    apply_writes(&mut g, None, &refusal).unwrap();
    let (more, paid, b) = inspected(&g);
    assert_eq!(b.self_bindings, [holder]);
    assert_eq!(more, fields + 1);
    assert_eq!(paid.nodes_read_bound, costs.nodes_read_bound + 1);
    assert_eq!(paid.held_bound_peak, costs.held_bound_peak + 1);
}
