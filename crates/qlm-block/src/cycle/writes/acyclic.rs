//! QLM identifies live dependencies. Knotrail checks reachability over the
//! same ordered uses and planned pairs, charging before each visit.
use super::{BTreeSet, Graph, Source, DEPENDENCY, IDENTITY};
use crate::cycle::selection::{EligibilityError, Visit};
use knotrail::acyclic;
use qlm_wgraph::basics::{NodeId, TypeId};
use std::cell::OnceCell;

struct Live<'a> {
    graph: &'a Graph,
    replaced: &'a BTreeSet<Source>,
    roles: OnceCell<Roles>,
}

struct Roles {
    types: [Option<TypeId>; DEPENDENCY.len()],
    identity: Option<TypeId>,
}

impl Live<'_> {
    // A plan containing only fresh sources and resident targets needs no graph reads.
    fn roles(&self) -> &Roles {
        self.roles.get_or_init(|| Roles {
            types: DEPENDENCY.map(|name| self.graph.types.get(name)),
            identity: self.graph.types.get(IDENTITY),
        })
    }
}

impl acyclic::Dependencies for Live<'_> {
    type Node = NodeId;

    type Resident = NodeId;

    fn resident(&self, node: NodeId) -> Option<NodeId> {
        (node < self.graph.len()).then_some(node)
    }

    fn dependents(&self, n: NodeId) -> impl ExactSizeIterator<Item = Option<NodeId>> {
        let roles = self.roles();
        self.graph
            .incoming_typed_visits(n, roles.types)
            .map(|entry| {
                let (rel, src) = entry?;
                (Some(rel) != roles.identity || !self.replaced.contains(&Source::Old(src)))
                    .then_some(src)
            })
    }

    fn is_leaf<S>(&self, n: NodeId, visit: &mut impl FnMut() -> Result<(), S>) -> Result<bool, S> {
        visit()?;
        if self.graph.out_degree(n) == 0 {
            return Ok(true);
        }
        for rel in self.roles().types.into_iter().flatten() {
            visit()?;
            if self.graph.relation_edges(n, rel).len() != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

pub(super) fn closes_cycle(
    g: &Graph,
    planned: &[(Source, &str, Source)],
    replaced: &BTreeSet<Source>,
    mut visit: &mut Visit<'_>,
) -> Result<bool, EligibilityError> {
    let live = Live {
        graph: g,
        replaced,
        roles: OnceCell::new(),
    };
    // Local ordinals preserve Source order (Old before Fresh). The caller
    // validated both indices against live Vecs of nonzero-sized elements,
    // so their lengths each fit isize and their sum fits usize. Never
    // publish a fresh ordinal or use it to read the live graph.
    let key = |s| match s {
        Source::Old(n) => n,
        Source::Fresh(i) => g.len() + i,
    };
    let pairs = planned.iter().map(|&(a, _, b)| (key(a), key(b)));
    acyclic::closes_cycle(&live, pairs, &mut visit)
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
            let mut visits = Vec::new();
            let decision = closes_cycle(&g, &planned, &replaced, &mut |reads, held| {
                visits.push((reads, held));
                Ok(())
            });
            assert_eq!(decision.unwrap(), expected);
            // Cancellation must also stop zero-read reservations and skipped uses.
            for stop in 0..visits.len() {
                let mut seen = 0;
                let refused = closes_cycle(&g, &planned, &replaced, &mut |reads, held| {
                    assert_eq!(visits[seen], (reads, held));
                    seen += 1;
                    if seen == stop + 1 {
                        return Err(EligibilityError::Cancelled);
                    }
                    Ok(())
                });
                assert!(matches!(refused, Err(EligibilityError::Cancelled)));
                assert_eq!(seen, stop + 1);
            }
        }
    }

    #[test]
    fn local_ordinals_keep_fresh_and_resident_sources_distinct() {
        use qlm_wgraph::{Mode, NodeKind, Predict, Provenance, StateBudgets};
        use Source::{Fresh, Old};
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 1,
            max_edges: 0,
            max_dense_values: 0,
        });
        g.add_node(
            NodeKind::Event,
            Provenance {
                mode: Mode::Supplied,
                by: None,
                op: "resident".into(),
            },
        )
        .unwrap();
        let plan = [
            (Old(0), IDENTITY, Fresh(0)),
            (Fresh(0), IDENTITY, Fresh(1)),
            (Fresh(1), IDENTITY, Old(0)),
        ];
        for len in 1..=plan.len() {
            let cycle =
                closes_cycle(&g, &plan[..len], &BTreeSet::new(), &mut |_, _| Ok(())).unwrap();
            assert_eq!(cycle, len == plan.len());
        }
        assert_eq!(g.len(), 1);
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
