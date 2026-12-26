//! The loops that QLM had before it used Knotrail's walk, kept as an oracle. Order and charges must agree exactly,
//! since commitment and expiry write in discovery order and a refusal must come at the same step.
use super::super::super::identity::IDENTITY_USE;
use super::*;
use crate::cycle::{GraphWrite, Place, REJECTED};
use qlm_alu::Value;
use qlm_wgraph::{Mode, Predict, Provenance, StateBudgets};

mod before {
    use super::*;
    pub(super) fn dependencies(
        g: &Graph,
        roots: impl Iterator<Item = NodeId>,
        deps: &[TypeId],
    ) -> Vec<NodeId> {
        let identity = g.types.get(names::IDENTITY);
        let mut seen = HashSet::new();
        let mut ordered = Vec::new();
        // discovery order: a queue of every node reached (Results and the mentions between them)
        let mut queue: Vec<NodeId> = Vec::new();
        let mut visit = |n: NodeId, queue: &mut Vec<NodeId>| {
            if !seen.insert(n) {
                return;
            }
            match g.kind(n) {
                Some(NodeKind::Result) if !is_true(g, n, names::COMMITTED) => queue.push(n),
                Some(NodeKind::Result) => {}
                _ => queue.push(n),
            }
        };
        for n in roots {
            visit(n, &mut queue);
        }
        let mut i = 0;
        while i < queue.len() {
            let n = queue[i];
            i += 1;
            let result = g.kind(n) == Some(NodeKind::Result);
            if result {
                ordered.push(n);
            }
            for &rel in deps {
                if !result && Some(rel) != identity {
                    continue;
                }
                for edge in g.edges(n, rel) {
                    visit(edge.dst, &mut queue);
                }
            }
        }
        ordered
    }
    pub(super) fn inverse<E>(
        g: &Graph,
        roots: &[NodeId],
        mut charge: impl FnMut(u64) -> Result<(), E>,
        mut stop: impl FnMut(NodeId) -> bool,
    ) -> Result<(), E> {
        let deps = dependency_types(g);
        let use_of = g.types.get(IDENTITY_USE);
        let mut seen = HashSet::new();
        let mut todo = Vec::new();
        let mut add = |n, todo: &mut Vec<NodeId>| {
            charge((seen.len() as u64 + 1) * 2)?;
            if seen.insert(n) {
                todo.push(n);
            }
            Ok::<(), E>(())
        };
        for &root in roots {
            add(root, &mut todo)?;
        }
        while let Some(n) = todo.pop() {
            if stop(n) {
                continue;
            }
            for &rel in &deps {
                if Some(rel) == use_of {
                    continue;
                }
                for child in g.incoming_sources(n, rel) {
                    add(child, &mut todo)?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn commit(g: &Graph, goal: NodeId, chosen: NodeId) -> Vec<GraphWrite> {
        let mut writes = vec![GraphWrite::Edge {
            from: Place::Node(goal),
            relation: names::ASKED.into(),
            to: Place::Node(chosen),
            weight: 1.0,
        }];
        let mut seen = std::collections::HashSet::new();
        let from = g.types.get(names::DERIVED_FROM);
        let mut todo = vec![chosen];
        while let Some(n) = todo.pop() {
            if g.kind(n) != Some(NodeKind::Result)
                || is_true(g, n, names::COMMITTED)
                || !seen.insert(n)
            {
                continue;
            }
            if is_true(g, n, REJECTED) {
                writes.push(GraphWrite::Attr {
                    at: Place::Node(n),
                    name: REJECTED.into(),
                    value: Value::Bool(false),
                });
            }
            writes.push(GraphWrite::Attr {
                at: Place::Node(n),
                name: names::COMMITTED.into(),
                value: Value::Bool(true),
            });
            todo.extend(
                from.into_iter()
                    .flat_map(|t| g.edges(n, t).into_iter().map(|e| e.dst)),
            );
        }
        writes
    }
}

/// A graph of Results and mentions with any dependency edges, cycles and repeats included.
fn graph(r: &mut impl FnMut(usize) -> usize) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    let n = 2 + r(9);
    g.set_state_budgets(StateBudgets {
        max_nodes: n,
        max_edges: 64,
        max_dense_values: 0,
    });
    for _ in 0..n {
        let kind = [NodeKind::Result, NodeKind::Result, NodeKind::Event][r(3)];
        let made = Provenance {
            mode: Mode::Supplied,
            by: None,
            op: "test".into(),
        };
        let node = g.add_node(kind, made).unwrap();
        for name in [names::COMMITTED, REJECTED] {
            if r(4) == 0 {
                let t = g.types.id(name);
                g.set_attr(node, t, Value::Bool(r(3) > 0)).unwrap();
            }
        }
    }
    for _ in 0..r(3 * n) {
        let t = g
            .types
            .id([names::DERIVED_FROM, names::IDENTITY, IDENTITY_USE][r(3)]);
        g.add_edge(r(n), t, r(n), 1.).unwrap();
    }
    g
}

#[test]
fn every_walk_keeps_the_order_the_charges_and_the_refusals_of_the_loop_it_replaced() {
    let mut x = 7u64;
    let mut r = move |n: usize| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) as usize % n
    };
    let (mut refused, mut found) = (0, 0);
    for _ in 0..4_000 {
        let g = graph(&mut r);
        let deps = dependency_types(&g);
        let roots: Vec<NodeId> = (0..r(4)).map(|_| r(g.len())).collect();
        assert_eq!(
            dependencies(&g, roots.iter().copied(), &deps),
            before::dependencies(&g, roots.iter().copied(), &deps)
        );
        let (goal, chosen) = (r(g.len()), r(g.len()));
        assert_eq!(
            super::super::commit(&g, goal, chosen),
            before::commit(&g, goal, chosen)
        );
        // the same nodes stop both, and the budget ends both at the same charge
        let stops: Vec<bool> = (0..g.len()).map(|_| r(4) == 0).collect();
        for limit in [usize::MAX, r(6), r(20)] {
            let run = |new: bool| {
                let (mut charges, mut visited) = (vec![], vec![]);
                let charge = |held| {
                    charges.push(held);
                    if charges.len() > limit {
                        Err(held)
                    } else {
                        Ok(())
                    }
                };
                let result = if new {
                    inverse(&g, &roots, charge, |n| {
                        visited.push(n);
                        if stops[n] {
                            Step::Past
                        } else {
                            Step::Into(())
                        }
                    })
                    .map(|done: Option<()>| assert_eq!(done, None))
                } else {
                    before::inverse(&g, &roots, charge, |n| {
                        visited.push(n);
                        stops[n]
                    })
                };
                (result, charges, visited)
            };
            let new = run(true);
            refused += usize::from(new.0.is_err());
            assert_eq!(new, run(false));
        }
        // an early finish charges nothing more and names the first committed dependant
        let root = r(g.len());
        let run = |new: bool| {
            let mut charges = vec![];
            let charge = |held| {
                charges.push(held);
                Ok::<_, Infallible>(())
            };
            let committed = |n| {
                n != root && g.kind(n) == Some(NodeKind::Result) && is_true(&g, n, names::COMMITTED)
            };
            let Ok(first) = if new {
                committed_dependant(&g, root, charge)
            } else if (0..g.len()).any(|n| is_true(&g, n, names::COMMITTED)) {
                let mut first = None;
                before::inverse(&g, &[root], charge, |n| {
                    if first.is_none() && committed(n) {
                        first = Some(n);
                    }
                    first.is_some()
                })
                .map(|()| first)
            } else {
                Ok(None)
            };
            (first, charges)
        };
        let new = run(true);
        found += usize::from(new.0.is_some());
        assert_eq!(new, run(false));
    }
    assert!(
        refused > 500 && found > 200,
        "{refused} refused, {found} found"
    );
}
