//! Exact fallback for a shared observation is the same wake, one request
//! at a time. A singleton has no later request to share the proof with.
use super::*;

const LIMITS: StepLimits = StepLimits {
    max_nodes_read: 10000,
    max_held: 256,
};

fn add_request(g: &mut Graph, roles: [NodeId; 3], class: u32) -> NodeId {
    let event = g.len();
    let [h, t, end] = roles.map(Place::Node);
    let mut writes = vec![];
    request(&mut writes, h, t, end, class, 1);
    apply_writes(g, None, &writes).unwrap();
    event
}

fn wake(g: &mut Graph, t: NodeId, events: &[NodeId], costs: &mut StepCosts) -> Result<(), Error> {
    resume(g, (t, None), events.to_vec(), 4, LIMITS, costs, &|| false)
}

#[derive(Clone, Copy, Debug)]
enum Case {
    Covered,
    SecondWriter,
    SameHolder,
    InterveningWrite,
}

#[test]
fn shared_covering_is_exactly_the_single_request_walk() {
    use Case::*;
    fn add_holder(g: &mut Graph, holder: NodeId) -> NodeId {
        let token = g.len();
        g.add(0);
        apply_writes(g, None, &[identify(token, holder)]).unwrap();
        token
    }

    for case in [Covered, SecondWriter, SameHolder, InterveningWrite] {
        let (mut g, [h, t, end], holder) = waiting();
        let first = affected(&g, h, LIMITS, &mut StepCosts::default(), &|| false).unwrap()[0];
        let other = add_holder(&mut g, holder);
        let writer = add_holder(&mut g, holder);
        let mut pending = vec![first];
        if matches!(case, InterveningWrite) {
            pending.push(add_request(&mut g, [h, t, end], 0));
        }
        let owner = if matches!(case, SameHolder) {
            writer
        } else {
            other
        };
        let second = add_request(&mut g, [owner, t, end], 1);
        pending.push(second);

        let observed = add_request(&mut g, [writer, t, end], 1);
        wake(&mut g, t, &[observed], &mut StepCosts::default()).unwrap();
        let v = binding(&g, observed).unwrap().unwrap().effect.unwrap();
        if matches!(case, SecondWriter) {
            // Two events claiming the same effect cannot prove a sole writer.
            let duplicate = add_request(&mut g, [writer, t, end], 1);
            apply_writes(
                &mut g,
                None,
                &[edge(Place::Node(duplicate), DONE, Place::Node(v))],
            )
            .unwrap();
        }
        versions::commit_binding(
            &mut g,
            super::super::super::Binding {
                source: holder,
                class: 1,
                target: holder + 1,
                revision: 2,
            },
            4,
        )
        .unwrap();
        assert_eq!(
            versions::not_current_charged(&g, v, |_| Ok::<_, Error>(())).unwrap(),
            Some(versions::NotCurrentCause::Superseded)
        );
        let mut coverage = peers::Coverage::default();
        let mut costs = StepCosts::default();
        let mut scan = peers::Scan {
            decoded: &[],
            g: &g,
            limits: LIMITS,
            costs: &mut costs,
            cancel: &|| false,
            retained: 0,
        };
        let op = |id| binding(&g, id).unwrap().unwrap();
        let cached = scan
            .same_observation(
                &op(first),
                holder,
                peers::Role::Covering(Some(&mut coverage)),
            )
            .unwrap();
        let uncached = scan
            .same_observation(&op(first), holder, peers::Role::Covering(None))
            .unwrap();
        assert_eq!(cached, uncached, "{case:?}");
        assert_eq!(
            coverage.covers(&op(second), &scan.current(owner).unwrap()),
            matches!(case, Covered | InterveningWrite)
        );
        let mut exact = g.clone();
        let mut single_cost = StepCosts::default();
        let expected = pending
            .iter()
            .try_for_each(|&n| wake(&mut exact, t, &[n], &mut single_cost));
        let initial = g.clone();
        let mut batch_cost = StepCosts::default();
        let actual = wake(&mut g, t, &pending, &mut batch_cost);
        assert_eq!(actual, expected, "{case:?}");
        if matches!(case, SameHolder) {
            assert_eq!(actual, Err(Error::Revision));
        } else {
            actual.unwrap();
        }
        assert_eq!(g.first_difference(&exact, &|_| false), None, "{case:?}");
        assert_eq!(g.mutation_revision(), exact.mutation_revision());
        assert_eq!(batch_cost.applications, single_cost.applications);
        assert_eq!(batch_cost.work, single_cost.work);
        assert_eq!(binding(&g, second).unwrap().unwrap().effect, None);
        match case {
            Covered => assert!(batch_cost.nodes_read_bound < single_cost.nodes_read_bound),
            InterveningWrite => {
                assert!(binding(&g, pending[1]).unwrap().unwrap().effect.is_some());
                // The independent write need not change the outcome. The
                // final request must still pay for its fresh inspection.
                // Compare two independent wakes separated at the write.
                // The batch can share only the initial trigger lookup.
                let mut split = initial;
                let mut paid = StepCosts::default();
                wake(&mut split, t, &pending[..2], &mut paid).unwrap();
                let mut trigger = 0;
                identity::checked_history(&split, t, &mut |cost, _| {
                    trigger += cost;
                    Ok::<_, Error>(())
                })
                .unwrap();
                wake(&mut split, t, &pending[2..], &mut paid).unwrap();
                assert_eq!(paid.nodes_read_bound - trigger, batch_cost.nodes_read_bound);
                assert!(batch_cost.nodes_read_bound < 272);
            }
            SecondWriter | SameHolder => assert_eq!(batch_cost.applications, 0),
        }
    }
}

#[test]
fn preflight_fields_match_fresh_reads_and_expire_on_a_peer_write() {
    let (mut g, [h, t, end], holder) = waiting();
    let mut costs = StepCosts::default();
    let first = affected(&g, h, LIMITS, &mut costs, &|| false).unwrap()[0];
    let second = add_request(&mut g, [h, t, end], 0);
    wake(&mut g, t, &[first, second], &mut costs).unwrap();
    let mut scratch = super::super::affected(
        &g,
        t,
        Some(holder + 1),
        LIMITS,
        &mut costs,
        &|| false,
        &mut 0,
    )
    .unwrap();
    assert_eq!(scratch.ids, [first, second]);
    assert_eq!(scratch.decoded.len(), 2);
    let read = |g: &Graph, decoded: &[Decoded], n| {
        let mut costs = StepCosts::default();
        let mut scan = peers::Scan {
            decoded,
            g,
            limits: LIMITS,
            costs: &mut costs,
            cancel: &|| false,
            retained: 0,
        };
        let mut seen = None;
        let event = scan.event(n, Some(holder), &mut seen).unwrap();
        (event, seen)
    };
    for n in [first, second] {
        assert_eq!(read(&g, &scratch.decoded, n), read(&g, &[], n));
    }
    let old = read(&g, &scratch.decoded, first);
    let revision = identity::checked_history(&g, t, &mut |_, _| Ok::<_, Error>(())).unwrap()[0];
    let writes = [edge(Place::Node(first), CHECK, Place::Node(revision))];
    let released = super::super::wake::invalidate_sources(&mut scratch.decoded, &writes);
    assert_eq!(released, (old.0).0.fields() + 3);
    scratch.held -= released;
    assert_eq!(
        super::super::wake::invalidate_sources(&mut scratch.decoded, &writes),
        0
    );
    apply_writes(&mut g, None, &writes).unwrap();
    assert!(matches!(scratch.decoded[0],Decoded::Invalidated(id) if id==first));
    assert!(matches!(&scratch.decoded[1],Decoded::Live(r,_) if r.node==second));
    assert_ne!(old, read(&g, &[], first));
    for n in [first, second] {
        assert_eq!(read(&g, &scratch.decoded, n), read(&g, &[], n));
    }
    // The normal wake may write to a previously decoded peer. Its outcome
    // must match a walk that re-reads every request from the current graph.
    let mut exact = g.clone();
    let mut charged = StepCosts::default();
    let expected = wake(&mut exact, t, &scratch.ids, &mut charged);
    let actual = resume(&mut g, (t, None), scratch, 4, LIMITS, &mut costs, &|| false);
    assert_eq!(actual, expected);
    actual.unwrap();
    assert_eq!(g.first_difference(&exact, &|_| false), None);
    assert_eq!(g.mutation_revision(), exact.mutation_revision());
}

#[test]
fn decoded_requests_are_charged_before_the_identity_change() {
    let (mut g, [h, t, end], holder) = waiting();
    let first = affected(&g, t, LIMITS, &mut StepCosts::default(), &|| false).unwrap()[0];
    let second = add_request(&mut g, [h, t, end], 0);
    wake(&mut g, t, &[first, second], &mut StepCosts::default()).unwrap();
    let initial = g.clone();
    let run = |limits, costs: &mut StepCosts| {
        super::super::affected(&g, t, Some(holder + 1), limits, costs, &|| false, &mut 0)
            .map(|w| (w.ids.clone(), w.held()))
    };
    let mut full = StepCosts::default();
    let (ids, retained) = run(LIMITS, &mut full).unwrap();
    assert_eq!(ids, [first, second]);
    assert!(full.held_bound_peak >= retained);
    let exact = StepLimits {
        max_nodes_read: full.nodes_read_bound,
        max_held: full.held_bound_peak,
    };
    for limits in [
        StepLimits {
            max_held: exact.max_held - 1,
            ..exact
        },
        StepLimits {
            max_nodes_read: exact.max_nodes_read - 1,
            ..exact
        },
    ] {
        let mut paid = StepCosts::default();
        assert_eq!(
            run(limits, &mut paid),
            Err(Error::Sequence(StateError::Budget("binding readiness")))
        );
        assert_eq!(paid, StepCosts::default());
    }
    let mut retry = StepCosts::default();
    assert_eq!(run(exact, &mut retry), Ok((ids, retained)));
    assert_eq!(retry, full);
    assert_eq!(g.first_difference(&initial, &|_| false), None);
    assert_eq!(g.mutation_revision(), initial.mutation_revision());
}

#[test]
fn retiring_a_version_rechecks_history_before_the_next_request() {
    for (depth, expected) in [(1, 5), (3, 11)] {
        let (mut g, [h, t, end], holder) = waiting();
        for _ in 1..depth {
            apply_writes(&mut g, None, &[identify(h, holder)]).unwrap();
        }
        let initial = affected(&g, h, LIMITS, &mut StepCosts::default(), &|| false).unwrap();
        wake(&mut g, h, &initial, &mut StepCosts::default()).unwrap();
        let prior = SlotView::of(&g).chain(holder, 1).unwrap()[0].node;
        let mut events = vec![];
        for class in [1, 0] {
            let mut writes = vec![];
            events.push(g.len());
            request(
                &mut writes,
                Place::Node(h),
                Place::Node(t),
                Place::Node(end),
                class,
                2,
            );
            apply_writes(&mut g, None, &writes).unwrap();
        }
        let run = |max, count| {
            let mut graph = g.clone();
            let mut costs = StepCosts::default();
            resume(
                &mut graph,
                (h, None),
                events[..count].to_vec(),
                max,
                LIMITS,
                &mut costs,
                &|| false,
            )
            .unwrap();
            assert_eq!(versions::is_retired(&graph, prior), max == 1);
            assert_eq!(
                SlotView::of(&graph).chain(holder, 0).unwrap().len(),
                count - 1
            );
            (graph, costs.nodes_read_bound)
        };
        // At limit one the first write retires the previous slot version.
        // At two the same write preserves the proof. Subtract each prefix
        // so only the cost of the second request is compared.
        let (retired, prefix) = run(1, 1);
        let (_, retained) = run(2, 1);
        let mut reads = 0;
        // The first write may itself introduce the version_of relation.
        // Measure a fresh history on the graph the second request sees.
        let chain = identity::checked_history(&retired, h, &mut |n, _| {
            reads += n;
            Ok::<_, Error>(())
        })
        .unwrap();
        assert_eq!(chain.len(), depth);
        assert_eq!(reads, expected);
        let after_retirement = run(1, 2).1 - prefix;
        let disjoint = run(2, 2).1 - retained;
        assert_eq!(after_retirement, disjoint + reads);
    }
}

#[test]
fn a_new_trigger_revision_in_the_first_plan_invalidates_the_second_history() {
    let (mut g, roles @ [h, _, _], holder) = waiting();
    // Give both arms the same relation vocabulary before measuring.
    apply_writes(&mut g, None, &[identify(h, holder)]).unwrap();
    let first = affected(&g, h, LIMITS, &mut StepCosts::default(), &|| false).unwrap();
    let second = add_request(&mut g, roles, 0);
    assert_eq!(first.len(), 1);
    let run = |replace, both| {
        let mut graph = g.clone();
        let mut costs = StepCosts::default();
        let mut requests = Wake::from(first.clone());
        if both {
            requests.ids.push(second);
        }
        if replace {
            // Same endpoint, new revision. An answer check alone misses stale reuse.
            requests.first_effects.push(identify(h, holder));
        }
        resume(
            &mut graph,
            (h, None),
            requests,
            4,
            LIMITS,
            &mut costs,
            &|| false,
        )
        .unwrap();
        (graph, costs.nodes_read_bound)
    };
    let (prefix, changed) = run(true, false);
    let mut reads = 0;
    let chain = identity::checked_history(&prefix, h, &mut |n, _| {
        reads += n;
        Ok::<_, Error>(())
    })
    .unwrap();
    assert_eq!(chain.len(), 3);
    assert_eq!(reads, 11);
    let (done, total) = run(true, true);
    let ordinary = run(false, true).1 - run(false, false).1;
    assert_eq!(total - changed, ordinary + reads);
    assert_eq!(SlotView::of(&done).chain(holder, 0).unwrap().len(), 1);
}

#[test]
fn a_pinned_replacement_holds_one_head_through_emission_and_releases_it() {
    let (g, [h, _, _], holder) = waiting();
    let (pin, _) = ObservedHead::history(&g, h, &mut |_, _| Ok::<_, Error>(())).unwrap();
    let prior = identity::history(&g, h).unwrap();
    let run = |limit| {
        let mut graph = g.clone();
        let mut journal = crate::state::WriteWork::default();
        let mut physical = crate::cycle::Physical::default();
        let result = graph.try_typed(limit, &mut journal, |mut tx| {
            crate::cycle::apply_edit(
                &mut tx,
                &[identify(h, holder), identify(h, holder)],
                &mut physical,
                &[pin],
                &mut |_, _| Ok(()),
            )?;
            assert_eq!(tx.scratch().0, tx.retained());
            Ok::<_, crate::cycle::WriteRefusal>(())
        });
        (graph, journal, result)
    };
    let (after, full, result) = run(256);
    result.unwrap();
    assert_eq!(full.peak_values, full.undo_values + 3);
    assert_eq!(identity::history(&after, h).unwrap()[2..], prior);
    let (refused, short, result) = run(full.peak_values - 1);
    assert!(result.is_err());
    assert!(short.changes > 0);
    assert_eq!(short.restored, short.changes);
    assert_eq!(g.first_difference(&refused, &|_| false), None);
    assert_eq!(g.mutation_revision(), refused.mutation_revision());
    let (retry, exact, result) = run(full.peak_values);
    result.unwrap();
    assert_eq!(exact, full);
    assert_eq!(after.first_difference(&retry, &|_| false), None);
}

#[test]
fn survivor_uses_incoming_order_at_every_read_and_retention_boundary() {
    use std::cell::Cell;
    let (mut g, [h, t, end], holder) = waiting();
    let first = affected(&g, h, LIMITS, &mut StepCosts::default(), &|| false).unwrap()[0];
    let mut events = vec![first];
    for _ in 0..4 {
        let other = g.len();
        g.add(0);
        apply_writes(&mut g, None, &[identify(other, holder)]).unwrap();
        events.push(add_request(&mut g, [other, t, end], 1));
    }
    let rel = g.types.get(TARGET).unwrap();
    let mut rows = 0;
    let mut cancels = 0;
    let mut readiness = 0;
    let mut dependencies = 0;
    let mut check_refusal = |result| match result {
        Err(Error::Sequence(StateError::Budget("binding readiness"))) => readiness += 1,
        Err(Error::Sequence(StateError::Budget("binding dependencies"))) => dependencies += 1,
        other => panic!("unexpected result with a short budget {other:?}"),
    };
    // All five-event permutations. Reinsert just the target uses.
    for i in 0..120 {
        let mut rank = i;
        let mut order = vec![];
        let mut left = events.clone();
        while !left.is_empty() {
            let n = left.len();
            order.push(left.remove(rank % n));
            rank /= n;
        }
        let mut view = g.clone();
        for &request in &order {
            view.remove_edges(request, rel).unwrap();
            view.add_edge(request, rel, t, 1.).unwrap();
        }
        assert_eq!(view.incoming(t, rel), order);
        for &request in &events {
            let op = binding(&view, request).unwrap().unwrap();
            // The previous request is the survivor of the same observation.
            let idx = order.iter().position(|&e| e == request).unwrap();
            let expected = idx.checked_sub(1).map(|j| order[j]);
            let run = |limits, cut| {
                let polls = Cell::new(0);
                let mut costs = StepCosts::default();
                let mut scan = peers::Scan {
                    decoded: &[],
                    g: &view,
                    limits,
                    costs: &mut costs,
                    cancel: &|| {
                        polls.set(polls.get() + 1);
                        polls.get() == cut
                    },
                    retained: 0,
                };
                let result = scan
                    .same_observation(&op, holder, peers::Role::Survivor)
                    .map(|p| p.map(|(event, _)| event.node));
                (result, costs, polls.get())
            };
            let (got, cost, polls) = run(LIMITS, 0);
            assert_eq!(got, Ok(expected));
            rows += 1;
            for n in 0..cost.nodes_read_bound {
                let (res, _, _) = run(
                    StepLimits {
                        max_nodes_read: n,
                        ..LIMITS
                    },
                    0,
                );
                check_refusal(res);
            }
            for n in 0..cost.held_bound_peak {
                let (res, _, _) = run(
                    StepLimits {
                        max_held: n,
                        ..LIMITS
                    },
                    0,
                );
                check_refusal(res);
            }
            for n in 1..=polls {
                assert_eq!(run(LIMITS, n).0, Err(Error::Cancelled));
                cancels += 1;
            }
            let exact = StepLimits {
                max_nodes_read: cost.nodes_read_bound,
                max_held: cost.held_bound_peak,
            };
            assert_eq!(run(exact, 0), (got, cost, polls));
        }
    }
    assert_eq!(
        (rows, readiness, dependencies, cancels),
        (600, 8640, 9600, 13200)
    );
}
