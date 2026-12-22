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
    g.types.id(crate::effects::state::names::VERSION_OF);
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
    assert!(noisy.1 >= clean.1 + 16);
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
