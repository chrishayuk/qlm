//! Candidate membership belongs to a Goal. An uncommitted Result can be
//! retired only when no remaining membership depends on it. All sets here
//! are transient traversals over one graph snapshot.
//!
//! Holders: another Goal's `candidate` membership, an observation's `expresses`
//! edge (a saying holds every Result that explains it, committed or not), and
//! the Results a settlement is about to express (`kept`, written in the same
//! list as the expiry).
//!
//! A closed Goal keeps its `candidate` edge to a Result it `asked` for. The
//! numeric read defers commitment and asks for nothing, so a closed Goal holds
//! nothing there. A policy that asks without committing would make the closed
//! Goal a holder that never lets go: [`super::commit`] asks and commits together
//! (see the test `asked_result_of_a_closed_goal_is_committed`).
use super::{is_true, names};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Edge, Graph, NodeKind};
use std::collections::HashSet;

/// Collect uncommitted Results once in stable discovery order. Traversal
/// stops at commitments, which already include the dependency closure.
fn dependencies(
    g: &Graph,
    roots: impl Iterator<Item = NodeId>,
    from: Option<TypeId>,
) -> Vec<NodeId> {
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();
    let mut visit = |n: NodeId, out: &mut Vec<NodeId>| {
        if seen.insert(n) && g.kind(n) == Some(NodeKind::Result) && !is_true(g, n, names::COMMITTED)
        {
            out.push(n);
        }
    };
    for n in roots {
        visit(n, &mut ordered);
    }
    if let Some(rel) = from {
        let mut i = 0;
        while i < ordered.len() {
            for edge in g.edges(ordered[i], rel) {
                visit(edge.dst, &mut ordered);
            }
            i += 1;
        }
    }
    ordered
}

/// Follow inverse dependencies to discover any other Goal that still
/// reaches an affected Result, even via a child outside the closing offer.
/// Each pass visits at most the bounded graph's nodes and adjacent edges.
/// Never iterate a hash set to schedule writes.
pub(super) fn retiring(
    g: &Graph,
    goal: NodeId,
    candidate: TypeId,
    items: &[Edge],
    kept: &[NodeId],
) -> Vec<NodeId> {
    let from = g.types.get(names::DERIVED_FROM);
    let observed = |n: NodeId| kept.contains(&n) || super::is_held(g, n);
    let mut retiring = dependencies(g, items.iter().map(|e| e.dst), from);
    let mut seen = HashSet::new();
    let mut pending = retiring.clone();
    let mut retained = Vec::new();
    while let Some(n) = pending.pop() {
        if !seen.insert(n) {
            continue;
        }
        if observed(n)
            || g.incoming(n, candidate)
                .into_iter()
                .any(|q| q != goal && g.kind(q) == Some(NodeKind::Goal))
        {
            retained.push(n);
        } else if let Some(rel) = from {
            pending.extend(
                g.incoming(n, rel)
                    .into_iter()
                    .filter(|&child| g.kind(child) == Some(NodeKind::Result)),
            );
        }
    }
    if !retained.is_empty() {
        let live: HashSet<_> = dependencies(g, retained.into_iter(), from)
            .into_iter()
            .collect();
        retiring.retain(|n| !live.contains(n));
    }
    retiring
}
