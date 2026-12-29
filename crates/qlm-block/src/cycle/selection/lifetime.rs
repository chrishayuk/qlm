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
use crate::state::{Edge, Graph, NodeKind};
use crate::state::{NodeId, TypeId};
use knotrail::walk::{walk, Order, Step};
use std::collections::HashSet;
use std::convert::Infallible;

#[cfg(test)]
mod walk_tests;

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
    let mut ordered = Vec::new();
    let Ok(None::<()>) = walk(
        Order::Breadth,
        roots,
        |_| Ok::<_, Infallible>(()),
        |n| {
            let result = g.kind(n) == Some(NodeKind::Result);
            if result {
                if is_true(g, n, names::COMMITTED) {
                    return Ok(Step::Past);
                }
                ordered.push(n);
            }
            let followed = deps.iter().filter(move |&&r| result || Some(r) == identity);
            Ok(Step::Into(followed.flat_map(move |&rel| {
                g.edges(n, rel).into_iter().map(|e| e.dst)
            })))
        },
    ) else {
        unreachable!("the walk is never told to stop")
    };
    ordered
}

/// One reverse traversal for edit protection and lifetime. Each incoming
/// edge is visited in graph order. An identity-only use depends on its
/// revision pin, never on the owner's unrelated prediction inputs.
fn inverse<T, E>(
    g: &Graph,
    roots: &[NodeId],
    mut charge: impl FnMut(u64) -> Result<(), E>,
    mut at: impl FnMut(NodeId) -> Step<(), T>,
) -> Result<Option<T>, E> {
    let deps = dependency_types(g);
    let use_of = g.types.get(super::super::identity::IDENTITY_USE);
    walk(
        Order::Newest,
        roots.iter().copied(),
        |held| charge((held.seen as u64 + 1) * 2),
        |n| {
            Ok(match at(n) {
                Step::Past => Step::Past,
                Step::Done(found) => Step::Done(found),
                Step::Into(()) => Step::Into(
                    deps.iter()
                        .filter(|&&rel| Some(rel) != use_of)
                        .flat_map(move |&rel| g.arrivals(n).sources(rel)),
                ),
            })
        },
    )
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
    inverse(g, &[root], charge, |n| {
        let protected = n != root
            && g.kind(n) == Some(NodeKind::Result)
            && g.attr(n, committed) == Some(&qlm_alu::Value::Bool(true));
        if protected {
            Step::Done(n)
        } else {
            Step::Into(())
        }
    })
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
    let Ok(None::<()>) = inverse(
        g,
        &retiring,
        |_| Ok::<_, Infallible>(()),
        |n| {
            if g.kind(n) != Some(NodeKind::Result) {
                return Step::Into(());
            }
            let held = kept.contains(&n)
                || super::is_held(g, n)
                || g.arrivals(n)
                    .sources(candidate)
                    .any(|q| q != goal && g.kind(q) == Some(NodeKind::Goal));
            if held {
                retained.push(n);
                return Step::Past;
            }
            Step::Into(())
        },
    ) else {
        unreachable!("the walk is never told to stop")
    };
    if !retained.is_empty() {
        let live: HashSet<_> = dependencies(g, retained.into_iter(), &deps)
            .into_iter()
            .collect();
        retiring.retain(|n| !live.contains(n));
    }
    retiring
}
