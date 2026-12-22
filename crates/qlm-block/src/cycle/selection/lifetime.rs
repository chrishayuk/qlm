//! Candidate membership belongs to a Goal. An uncommitted Result can be
//! retired only when no remaining membership depends on it. All sets here
//! are transient traversals over one graph snapshot.
//!
//! Holders: another Goal's `candidate` membership, an observation's `expresses`
//! edge (a saying holds every Result that explains it, committed or not), and
//! the Results a settlement is about to express (`kept`, written in the same
//! list as the expiry).
//!
//! Dependencies are followed over [`names::DEPENDENCY`]: a Result's
//! `derived_from` sources, and through a mention its `identity` candidates. A
//! held Result derived from a mention whose identity is unresolved holds every
//! Result the mention may be: downstream holders protect their witnesses (D2).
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

/// The interned [`names::DEPENDENCY`] relations of `g` (those it has), in order.
fn dependency_types(g: &Graph) -> Vec<TypeId> {
    names::DEPENDENCY
        .iter()
        .filter_map(|name| g.types.get(name))
        .collect()
}

/// Collect uncommitted Results once in stable discovery order. Traversal
/// stops at commitments, which already include the dependency closure. A
/// Result's sources are followed over every dependency relation; a node that
/// is not a Result (a mention) is passed through, never collected, and only
/// its identity candidates are followed on.
fn dependencies(g: &Graph, roots: impl Iterator<Item = NodeId>, deps: &[TypeId]) -> Vec<NodeId> {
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

/// One reverse traversal for edit protection and lifetime. Each incoming
/// edge is visited in graph order. An identity-only use depends on its
/// revision pin, never on the owner's unrelated prediction inputs.
fn inverse<E>(
    g: &Graph,
    roots: &[NodeId],
    mut charge: impl FnMut(u64) -> Result<(), E>,
    mut stop: impl FnMut(NodeId) -> bool,
) -> Result<(), E> {
    let deps = dependency_types(g);
    let use_of = g.types.get(super::super::identity::IDENTITY_USE);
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

pub(crate) fn committed_dependant<E>(
    g: &Graph,
    root: NodeId,
    charge: impl FnMut(u64) -> Result<(), E>,
) -> Result<Option<NodeId>, E> {
    let Some(committed) = g.types.get(names::COMMITTED) else {
        return Ok(None);
    };
    // An empty exact index proves there can be no protected
    // descendant. Do not enumerate the uncommitted prediction DAG.
    if g.matching_nodes(committed, &qlm_alu::Value::Bool(true))
        .next()
        .is_none()
    {
        return Ok(None);
    }
    let mut found = None;
    inverse(g, &[root], charge, |n| {
        if found.is_none()
            && n != root
            && g.kind(n) == Some(NodeKind::Result)
            && g.attr(n, committed) == Some(&qlm_alu::Value::Bool(true))
        {
            found = Some(n);
        }
        found.is_some()
    })?;
    Ok(found)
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
    let deps = dependency_types(g);
    let mut retiring = dependencies(g, items.iter().map(|e| e.dst), &deps);
    let mut retained = Vec::new();
    let Ok(()) = inverse(
        g,
        &retiring,
        |_| Ok::<_, std::convert::Infallible>(()),
        |n| {
            if g.kind(n) != Some(NodeKind::Result) {
                return false;
            }
            let held = kept.contains(&n)
                || super::is_held(g, n)
                || g.incoming_sources(n, candidate)
                    .any(|q| q != goal && g.kind(q) == Some(NodeKind::Goal));
            if held {
                retained.push(n);
            }
            held
        },
    );
    if !retained.is_empty() {
        let live: HashSet<_> = dependencies(g, retained.into_iter(), &deps)
            .into_iter()
            .collect();
        retiring.retain(|n| !live.contains(n));
    }
    retiring
}
