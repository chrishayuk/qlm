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
    if planned.is_empty() {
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
    let mut loaded = BTreeSet::new();
    let types = DEPENDENCY.map(|name| g.types.get(name));
    let identity = g.types.get(IDENTITY);
    for (root, ends) in &targets {
        if matches!(root, Source::Fresh(_)) && !incoming.contains_key(root) {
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
}
