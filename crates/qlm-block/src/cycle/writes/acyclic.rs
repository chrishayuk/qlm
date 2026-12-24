//! A new dependency a → b closes a cycle exactly when b can reach
//! a through retained and planned edges. Start at the sources, in
//! reverse. Existing dependencies cannot point to a fresh allocation.
//! Share each resident node's incoming scan across the whole write.
use super::{BTreeMap, BTreeSet, Graph, Source, DEPENDENCY, IDENTITY};
use crate::cycle::selection::{EligibilityError, Visit};

pub(super) fn closes_cycle(
    g: &Graph,
    planned: &[(Source, &str, Source)],
    replaced: &BTreeSet<Source>,
    visit: &mut Visit<'_>,
) -> Result<bool, EligibilityError> {
    // New allocations cannot be reached from any resident node.
    if planned
        .iter()
        .all(|(a, _, b)| matches!((a, b), (Source::Fresh(_), Source::Old(_))))
    {
        return Ok(false);
    }
    let mut incoming = BTreeMap::<Source, BTreeSet<Source>>::new();
    let mut targets = BTreeMap::<Source, BTreeSet<Source>>::new();
    // Two source/destination index entries per distinct planned pair.
    let mut held = 0;
    for &(a, _, b) in planned {
        if a == b {
            return Ok(true);
        }
        visit(0, held + 4)?;
        if targets.entry(a).or_default().insert(b) {
            incoming.entry(b).or_default().insert(a);
            held += 4;
        }
    }
    // When all additions point to one destination, every reverse walk
    // asks the same reachability question. A completed scan of an old
    // predecessor then covers that node for all subsequent sources.
    // Capture this before the map also indexes retained graph edges.
    let one_end = incoming.len() == 1;
    let mut loaded = BTreeSet::new();
    let types = DEPENDENCY.map(|name| g.types.get(name));
    let identity = g.types.get(IDENTITY);
    // Single non-self pair. The only possible return path starts at
    // the destination. A leaf has none, even after this addition.
    if one_end && targets.len() == 1 && matches!(targets.keys().next(), Some(Source::Old(_))) {
        if let Some(Source::Old(to)) = incoming.keys().next() {
            visit(1, held)?;
            if g.out_degree(*to) == 0 {
                return Ok(false);
            }
            let mut any = false;
            for rel in types.into_iter().flatten() {
                visit(1, held)?;
                if g.relation_edges(*to, rel).len() != 0 {
                    any = true;
                    break;
                }
            }
            if !any {
                return Ok(false);
            }
        }
    }
    for (root, ends) in &targets {
        if matches!(root, Source::Fresh(_)) && !incoming.contains_key(root) {
            continue;
        }
        if one_end && matches!(root, Source::Old(n) if loaded.contains(n)) {
            continue;
        }
        visit(0, held + 2)?;
        let mut seen = BTreeSet::from([*root]);
        let mut todo = vec![*root];
        while let Some(node) = todo.pop() {
            let frontier = 2 * seen.len() as u64;
            if let Source::Old(n) = node {
                if !loaded.contains(&n) {
                    // One visit for each incoming position, including
                    // unrelated roles. A failed lookup still costs one.
                    visit(1, held + frontier + 1)?;
                    held += 1;
                    loaded.insert(n);
                    let mut links = g.incoming_typed_visits(n, types);
                    for i in 0..links.len() {
                        if i > 0 {
                            visit(1, held + frontier)?;
                        }
                        let Some((rel, src)) = links.next().expect("incoming length") else {
                            continue;
                        };
                        let prior = Source::Old(src);
                        if Some(rel) == identity && replaced.contains(&prior) {
                            continue;
                        }
                        visit(0, held + frontier + 2)?;
                        if incoming.entry(node).or_default().insert(prior) {
                            held += 2;
                        }
                    }
                }
            }
            for &prior in incoming.get(&node).into_iter().flatten() {
                if ends.contains(&prior) {
                    return Ok(true);
                }
                if one_end && matches!(prior, Source::Old(n) if loaded.contains(&n)) {
                    continue;
                }
                if !seen.contains(&prior) {
                    visit(0, held + 2 * (seen.len() as u64 + 1))?;
                    seen.insert(prior);
                    todo.push(prior);
                }
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Whether adding the `planned` dependency edges (source, target) closes a cycle, where `existing(s)` gives the
    /// targets `s` already depends on that the same list leaves in place. Each planned edge a -> b closes one when b
    /// already reaches a. Generic over the node handle, so a list's nodes not yet on the graph are covered.
    fn forward<S: Ord + Copy>(planned: &[(S, S)], existing: impl Fn(S) -> Vec<S>) -> bool {
        use std::collections::BTreeSet;
        let next = |s: S| -> Vec<S> {
            let mut v = existing(s);
            v.extend(planned.iter().filter(|e| e.0 == s).map(|e| e.1));
            v
        };
        planned.iter().any(|&(a, b)| {
            let (mut seen, mut todo) = (BTreeSet::new(), vec![b]);
            while let Some(s) = todo.pop() {
                if s == a {
                    return true;
                }
                if seen.insert(s) {
                    todo.extend(next(s));
                }
            }
            false
        })
    }

    #[test]
    fn reverse_cycle_check_matches_forward_reachability() {
        use qlm_wgraph::{Mode, NodeKind, Predict, Provenance, StateBudgets};
        let mut seed = 72u64;
        let mut bit = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 63 != 0
        };
        for _ in 0..512 {
            let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
            g.set_state_budgets(StateBudgets {
                max_nodes: 5,
                max_edges: 32,
                max_dense_values: 0,
            });
            for _ in 0..5 {
                g.add_node(
                    NodeKind::Event,
                    Provenance {
                        mode: Mode::Supplied,
                        by: None,
                        op: "cycle".into(),
                    },
                )
                .unwrap();
            }
            let mut replaced = BTreeSet::new();
            for a in 0..5 {
                if bit() {
                    replaced.insert(Source::Old(a));
                }
                for b in 0..5 {
                    for name in DEPENDENCY.into_iter().chain(["other"]) {
                        if bit() && bit() && bit() {
                            let rel = g.types.id(name);
                            g.add_edge(a, rel, b, 1.).unwrap();
                        }
                    }
                }
            }
            let node = |i| {
                if i < 5 {
                    Source::Old(i)
                } else {
                    Source::Fresh(i - 5)
                }
            };
            let mut planned = vec![];
            for a in 0..7 {
                for b in 0..7 {
                    if bit() && bit() && bit() && bit() {
                        planned.push((node(a), IDENTITY, node(b)));
                    }
                }
            }
            let pairs = planned.iter().map(|&(a, _, b)| (a, b)).collect::<Vec<_>>();
            let expected = forward(&pairs, |a| {
                let Source::Old(n) = a else { return vec![] };
                g.out_edges(n)
                    .iter()
                    .filter(|e| {
                        let name = g.types.name(e.rel);
                        DEPENDENCY.contains(&name) && !(name == IDENTITY && replaced.contains(&a))
                    })
                    .map(|e| Source::Old(e.dst))
                    .collect()
            });
            assert_eq!(
                closes_cycle(&g, &planned, &replaced, &mut |_, _| Ok(())).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn leaf_proof_pays_before_access_and_falls_back_for_a_return_path() {
        use qlm_wgraph::{Mode, NodeKind, Predict, Provenance, StateBudgets};
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 2,
            max_edges: 2,
            max_dense_values: 0,
        });
        for _ in 0..2 {
            g.add_node(
                NodeKind::Event,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "sink".into(),
                },
            )
            .unwrap();
        }
        let name = crate::cycle::selection::names::DERIVED_FROM;
        let dependency = g.types.id(name);
        let other = g.types.id("other");
        let planned = [(Source::Old(0), name, Source::Old(1))];
        let run = |g: &Graph, mut budget: u64| {
            closes_cycle(g, &planned, &BTreeSet::new(), &mut |n, _| {
                budget = budget.checked_sub(n).ok_or(EligibilityError::Budget)?;
                Ok(())
            })
        };
        assert!(matches!(run(&g, 0), Err(EligibilityError::Budget)));
        assert!(!run(&g, 1).unwrap());
        g.add_edge(1, other, 0, 1.).unwrap();
        assert!(matches!(run(&g, 1), Err(EligibilityError::Budget)));
        assert!(!run(&g, 2).unwrap());
        g.add_edge(1, dependency, 0, 1.).unwrap();
        assert!(matches!(run(&g, 2), Err(EligibilityError::Budget)));
        assert!(run(&g, 10).unwrap());
        let fresh = [(Source::Fresh(0), name, Source::Old(1))];
        assert!(
            !closes_cycle(&g, &fresh, &BTreeSet::new(), &mut |_, _| panic!(
                "unreachable source"
            ))
            .unwrap()
        );
    }

    #[test]
    fn shared_predecessors_are_walked_once_only_for_the_same_destination() {
        use qlm_wgraph::{Mode, NodeKind, Predict, Provenance, StateBudgets};
        const N: usize = 64;
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        let sink = N * 2;
        g.set_state_budgets(StateBudgets {
            max_nodes: sink + 1,
            max_edges: N,
            max_dense_values: 0,
        });
        for _ in 0..=sink {
            g.add_node(
                NodeKind::Event,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "shared sources".into(),
                },
            )
            .unwrap();
        }
        let name = crate::cycle::selection::names::DERIVED_FROM;
        let rel = g.types.id(name);
        // N sources have a common chain of N predecessors. All planned
        // edges initially point to the same node outside this chain.
        for root in 0..N {
            g.add_edge(N, rel, root, 1.).unwrap();
        }
        for n in N + 1..sink {
            g.add_edge(n, rel, n - 1, 1.).unwrap();
        }
        let mut planned: Vec<_> = (0..N)
            .map(|root| (Source::Old(root), name, Source::Old(sink)))
            .collect();
        let mut reads = 0;
        let mut reservations = 0;
        assert!(!closes_cycle(&g, &planned, &BTreeSet::new(), &mut |n, _| {
            reads += n;
            reservations += 1;
            Ok(())
        })
        .unwrap());
        // Physical graph visits alone miss a quadratic in-memory walk.
        // Each new frontier entry also requires a scratch reservation.
        assert_eq!(reads, 2 * N as u64);
        assert!(reservations <= 8 * N);

        // A different destination on the final edge requires a new
        // proof. It reaches that source through the same predecessors.
        planned[N - 1].2 = Source::Old(sink - 1);
        assert!(closes_cycle(&g, &planned, &BTreeSet::new(), &mut |_, _| Ok(())).unwrap());
        planned[N - 1].2 = Source::Old(sink);
        g.add_edge(sink, rel, sink - 1, 1.).unwrap();
        assert!(closes_cycle(&g, &planned, &BTreeSet::new(), &mut |_, _| Ok(())).unwrap());
    }
}
