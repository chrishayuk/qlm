//! Charge physical scans while preserving distinct requests and uses.
use super::*;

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
        g.arrivals(end).visits([g.types.get(HOLDER)]).last(),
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

// Membership and candidate payloads are logical. Reverse checks,
// outgoing misses and repeated pin validation are physical visits.
#[test]
fn irrelevant_edges_consume_reads_without_becoming_dependencies() {
    use crate::cycle::{
        identity::reference,
        selection::{ineligibility_charged, EligibilityError},
    };
    let (mut g, [h, t, end], holder) = waiting();
    let derived = g.types.id(DERIVED_FROM);
    let use_of = g.types.id(identity::IDENTITY_USE);
    let pin = identity::revision(&g, t).unwrap().unwrap();
    let noise = g.types.id("unrelated");
    let measure = |g: &Graph, n| {
        let mut read = 0;
        let mut peak = 0;
        let status = ineligibility_charged(g, n, &mut |cost, held| {
            read += cost;
            peak = peak.max(held);
            Ok(())
        })
        .unwrap();
        (status, read, peak)
    };
    let base = measure(&g, holder);
    for _ in 0..16 {
        g.add_edge(end, noise, t, 1.).unwrap();
    }
    assert_eq!(measure(&g, holder), base);
    for _ in 0..16 {
        g.add_edge(holder, noise, h, 1.).unwrap();
    }
    let empty = measure(&g, holder);
    assert_eq!((empty.0, empty.2), (base.0, base.2));
    assert!(empty.1 >= base.1 + 16);
    g.add_edge(holder, use_of, t, 1.).unwrap();
    g.add_edge(holder, derived, pin, 1.).unwrap();
    // With no successor relation interned there would be no reverse scan.
    g.types.id(crate::slots::versions::names::VERSION_OF);
    let clean = measure(&g, holder);
    let support = reference::uses(&g, holder).unwrap();
    assert_eq!(support.len(), 1);
    assert_eq!((support[0].owner, support[0].revision), (t, pin));
    for _ in 0..16 {
        g.add_edge(end, noise, pin, 1.).unwrap();
    }
    let noisy = measure(&g, holder);
    assert_eq!((clean.0, noisy.0), (None, None));
    assert_eq!(clean.2, noisy.2);
    // These edges still exist, but the reverse version lookup no
    // longer reads them. A real successor candidate must be visited.
    assert_eq!(noisy, clean);
    assert_eq!(g.arrivals(pin).sources(noise).count(), 16);
    let version = g
        .types
        .get(crate::slots::versions::names::VERSION_OF)
        .unwrap();
    let mut linked = g.clone();
    for _ in 0..16 {
        linked.add_edge(end, version, pin, 1.).unwrap();
    }
    let other_kind = measure(&linked, holder);
    assert_eq!(other_kind.0, clean.0);
    assert!(other_kind.1 >= clean.1 + 16);
    let rev = g.mutation_revision();
    let mut left = noisy.1 - 1;
    assert_eq!(
        ineligibility_charged(&g, holder, &mut |cost, _| {
            left = left.checked_sub(cost).ok_or(EligibilityError::Budget)?;
            Ok(())
        }),
        Err(EligibilityError::Budget)
    );
    let mut count = 0;
    assert_eq!(
        ineligibility_charged(&g, holder, &mut |_, _| {
            count += 1;
            if count == 9 {
                Err(EligibilityError::Cancelled)
            } else {
                Ok(())
            }
        }),
        Err(EligibilityError::Cancelled)
    );
    assert_eq!(rev, g.mutation_revision());
    assert_eq!(reference::uses(&g, holder).unwrap(), support);
    assert_eq!(measure(&g, holder), noisy);
}

#[test]
fn an_effect_requires_a_unique_indexed_holder_before_admission() {
    let (mut g, [h, _, end], holder) = waiting();
    let limits = StepLimits {
        max_nodes_read: 512,
        max_held: 128,
    };
    let mut costs = StepCosts::default();
    let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
    let op = ids[0];
    resume(
        &mut g,
        (h, None),
        ids.clone(),
        4,
        limits,
        &mut costs,
        &|| false,
    )
    .unwrap();
    let request = binding(&g, op).unwrap().unwrap();
    let v = request.effect.unwrap();
    let inspect_cost = |g: &Graph| {
        let mut audit = StepCosts::default();
        assert_eq!(affected(g, h, limits, &mut audit, &|| false).unwrap(), ids);
        audit
    };
    let base = inspect_cost(&g);
    let noise = g.types.id("noise");
    for _ in 0..16 {
        g.add_edge(end, noise, holder, 1.).unwrap();
    }
    assert_eq!(inspect_cost(&g), base);
    for _ in 0..16 {
        g.add_edge(v, noise, end, 1.).unwrap();
    }
    // The effect acquired 16 unrelated links. No typed owner visit
    // can consume any of them, even on a full admission scan.
    assert_eq!(g.outgoing(v).as_slice().len(), 7 + 16);
    let full = inspect_cost(&g);
    assert_eq!(full, base);
    assert_eq!(binding(&g, op).unwrap(), Some(request));
    let before = g.mutation_revision();
    let mut blank = StepCosts::default();
    let short = StepLimits {
        max_nodes_read: full.nodes_read_bound - 1,
        ..limits
    };
    assert_eq!(
        affected(&g, h, short, &mut blank, &|| false),
        Err(Error::Sequence(StateError::Budget("binding readiness")))
    );
    for cut in 1..=full.nodes_read_bound {
        let calls = std::cell::Cell::new(0);
        assert_eq!(
            affected(&g, h, limits, &mut blank, &|| {
                calls.set(calls.get() + 1);
                calls.get() == cut
            }),
            Err(Error::Cancelled)
        );
        assert_eq!(blank, StepCosts::default());
    }
    assert_eq!(g.mutation_revision(), before);

    let of = g
        .types
        .get(crate::slots::versions::names::STATE_OF)
        .unwrap();
    for second in [None, Some(holder), Some(holder + 1)] {
        let mut broken = g.clone();
        match second {
            Some(n) => broken.add_edge(v, of, n, 1.).unwrap(),
            None => {
                broken.remove_edges(v, of).unwrap();
            }
        }
        assert!(!versions::is_version(&broken, v));
        assert_eq!(binding(&broken, op), Err(Error::Incomplete));
        assert_eq!(
            affected(&broken, h, limits, &mut blank, &|| false),
            Err(Error::Incomplete)
        );
        assert_eq!(blank, StepCosts::default());
    }
}

#[test]
fn a_restatement_must_name_the_actual_head_even_at_the_same_tick() {
    let (mut g, [h, _, end], holder) = waiting();
    let limits = StepLimits {
        max_nodes_read: 512,
        max_held: 128,
    };
    let mut costs = StepCosts::default();
    let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
    let op = ids[0];
    resume(&mut g, (h, None), ids, 4, limits, &mut costs, &|| false).unwrap();
    let effect = binding(&g, op).unwrap().unwrap().effect.unwrap();
    let at = || BindingWrite {
        revision: 1,
        new: 0,
        observed_at: Some(Place::Node(end)),
        provenance: Provenance {
            mode: Mode::Observed,
            by: None,
            op: TRANSITION.into(),
        },
    };
    let plan = |g: &Graph, allowed: &[NodeId]| {
        SlotView::of(g).plan_binding(
            Place::Node(holder),
            Some(holder),
            1,
            Place::Node(holder + 1),
            Retain::Span {
                max: 4,
                pins: &Pins::default(),
                restate: allowed,
                again: false,
                charge: &mut |_, _| Ok(()),
            },
            at(),
        )
    };
    assert!(plan(&g, &[effect]).is_ok());
    assert!(matches!(plan(&g, &[]), Err(Error::Revision)));
    let clear = SlotView::of(&g).plan_clear(holder, 1, at()).unwrap();
    apply_writes(&mut g, None, &clear).unwrap();
    let withdrawal = SlotView::of(&g).chain(holder, 1).unwrap()[0].node;
    assert_ne!(withdrawal, effect);
    let before = g.mutation_revision();
    assert!(matches!(plan(&g, &[effect]), Err(Error::Revision)));
    assert!(plan(&g, &[withdrawal]).is_ok());
    assert_eq!(g.mutation_revision(), before);
}

#[test]
fn reading_a_slot_version_checks_both_roles_without_other_edges() {
    use crate::slots::SlotWriteError;
    let (mut g, [h, _, end], holder) = waiting();
    let limits = StepLimits {
        max_nodes_read: 512,
        max_held: 128,
    };
    let mut costs = StepCosts::default();
    let ids = affected(&g, h, limits, &mut costs, &|| false).unwrap();
    let op = ids[0];
    resume(&mut g, (h, None), ids, 4, limits, &mut costs, &|| false).unwrap();
    let v = binding(&g, op).unwrap().unwrap().effect.unwrap();
    let before = SlotView::of(&g).held(v).unwrap().unwrap();
    let value = g.types.get(versions::names::VALUE_OF).unwrap();
    assert_eq!(g.edges(v, value)[0].dst, before.0);
    let noise = g.types.id("noise");
    // This binding has seven links before noise is added.
    let original = 7;
    // Unrelated arcs away from this version do not enter the walk.
    for _ in 0..16 {
        g.add_edge(end, noise, holder, 1.).unwrap();
    }
    for extra in [0, 16] {
        for _ in 0..extra {
            g.add_edge(v, noise, end, 1.).unwrap();
        }
        let revision = g.mutation_revision();
        let old_reads = original + extra;
        assert_eq!(g.outgoing(v).as_slice().len(), old_reads);
        let reads = 2;
        for permit in 0..=old_reads {
            let mut seen = 0;
            let result = SlotView::of(&g).held_charged(v, || {
                if seen == permit {
                    return Err(SlotWriteError::Cancelled);
                }
                seen += 1;
                Ok(())
            });
            assert_eq!(seen, permit.min(reads));
            if permit >= reads {
                assert_eq!(result, Ok(Some(before)));
            } else {
                assert_eq!(result, Err(SlotWriteError::Cancelled));
            }
            assert_eq!(g.mutation_revision(), revision);
        }
    }
    for duplicate in [None, Some(before.0), Some(holder)] {
        let mut broken = g.clone();
        let expected = if let Some(dest) = duplicate {
            broken.add_edge(v, value, dest, 1.).unwrap();
            versions::VersionError::SeveralValues
        } else {
            broken.remove_edges(v, value).unwrap();
            versions::VersionError::NoValue
        };
        assert_eq!(versions::value(&broken, v), Err(expected));
        assert_eq!(
            SlotView::of(&broken).held(v),
            Err(SlotWriteError::Incomplete)
        );
    }
}

/// LI-14: which version makes room when a slot of two is full, for a write that says the head's observation again.
/// Tested here because no session edit is known to reach the refusal: the read that pins a head is followed by a newer
/// observation in the same slot.
#[test]
fn an_unchanged_write_never_retires_another_observation() {
    let (mut g, [_, _, end], holder) = waiting();
    let bound = |target, revision| versions::Binding {
        source: holder,
        class: 1,
        target,
        revision,
    };
    versions::commit_binding(&mut g, bound(holder + 1, 1), 2).unwrap();
    versions::commit_binding(&mut g, bound(holder + 1, 2), 2).unwrap();
    let (head, other) = {
        let chain = SlotView::of(&g).chain(holder, 1).unwrap();
        (chain[0].node, chain[1].node)
    };
    // every link read to choose, within an allowance of `left` links
    let within = |g: &Graph, value: NodeId, again: bool, left: &mut u64| {
        let writes = SlotView::of(g).plan_binding(
            Place::Node(holder),
            Some(holder),
            1,
            Place::Node(value),
            Retain::Span {
                max: 2,
                pins: &Pins::default(),
                restate: &[head],
                again,
                charge: &mut |reads, _| {
                    *left = left
                        .checked_sub(reads)
                        .ok_or(crate::cycle::selection::EligibilityError::Budget)?;
                    Ok(())
                },
            },
            BindingWrite {
                revision: 2,
                new: 0,
                observed_at: None,
                provenance: Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: TRANSITION.into(),
                },
            },
        )?;
        let gone = writes.iter().find_map(|w| match w {
            GraphWrite::RetireSlot(r) => Some(r.parts().0.clone()),
            _ => None,
        });
        Ok::<_, Error>(gone.unwrap())
    };
    let room = |g: &Graph, value, again| within(g, value, again, &mut 512);
    let (same, corrected) = (holder + 1, end);
    // the head's own request writes again: its last version makes room, whatever it now says
    assert_eq!(room(&g, same, true), Ok(Place::Node(head)));
    assert_eq!(room(&g, corrected, true), Ok(Place::Node(head)));
    // an experimenter's write at the same revision leaves the head to be corrected later
    assert_eq!(room(&g, same, false), Ok(Place::Node(other)));
    // DB-79: an unread head whose request wrote it last. Its consumers are read, then its requests, and each
    // request's links from the newest back to its last effect
    {
        let mut g = g.clone();
        let done = g.types.id(DONE);
        let noise = g.types.id("noise");
        let request = g.nodes_of(NodeKind::Event)[0];
        g.add_edge(request, done, head, 1.).unwrap();
        g.add_edge(request, noise, end, 1.).unwrap();
        let into = |n| g.arrivals(n).visits([None]).len() as u64;
        let links = into(other) + 2 * into(head) + 2;
        assert_eq!(
            within(&g, same, true, &mut { links }),
            Ok(Place::Node(head))
        );
        assert!(matches!(
            within(&g, same, true, &mut { links - 1 }),
            Err(Error::Eligibility(_))
        ));
    }
    // a consumer rests on the head: only a correction may cost the other observation
    let derived = g.types.id(DERIVED_FROM);
    let reader = g.nodes_of(NodeKind::Token)[0];
    g.add_edge(reader, derived, head, 1.).unwrap();
    assert!(matches!(
        room(&g, same, true),
        Err(Error::AllVersionsRequired { limit: 2, .. })
    ));
    assert_eq!(room(&g, corrected, true), Ok(Place::Node(other)));
    // DB-79: the exact allowance chooses the same version, one link fewer chooses none
    let revision = g.mutation_revision();
    for (value, again, chosen) in [(corrected, true, other), (same, false, other)] {
        let mut left = 512;
        within(&g, value, again, &mut left).unwrap();
        let links = 512 - left;
        assert!(links > 0);
        assert_eq!(
            within(&g, value, again, &mut { links }),
            Ok(Place::Node(chosen))
        );
        for short in 0..links {
            assert_eq!(
                within(&g, value, again, &mut { short }),
                Err(Error::Eligibility(
                    crate::cycle::selection::EligibilityError::Budget
                ))
            );
        }
    }
    assert_eq!(g.mutation_revision(), revision);
}
