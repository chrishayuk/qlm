//! **Version chains**: how a node on the working graph is superseded, and what is current.
//!
//! A version node `v` of a node `h`'s relation:
//! - `v --state_of--> h`;
//! - attribute [`names::RELATION`], the relation's interned type;
//! - `v --version_of--> u`, the version it supersedes (none for the first).
//!
//! The chain from the newest version is the whole history, newest first. A superseded version keeps what it held.
//! The cycle's identity revisions ([`crate::cycle::identity`]) are the one relation that is versioned.
//!
//! Every write is a write list applied by [`crate::cycle::apply_writes`] (all or nothing).

use crate::cycle::{GraphWrite, Place};
use crate::state::{Graph, NodeId, NodeKind, TypeId};
use qlm_alu::Value;
use std::collections::BTreeSet;

/// The graph names of version nodes.
pub mod names {
    /// Version node → the node whose state it is.
    pub const STATE_OF: &str = "state_of";
    /// Version node → the version it supersedes.
    pub const VERSION_OF: &str = "version_of";
    /// A version node's relation.
    pub const RELATION: &str = "relation";
}
use names::{RELATION, STATE_OF, VERSION_OF};

/// The kind of a version node: a stated relation is an event of the text (or of an intervention).
pub const VERSION_KIND: NodeKind = NodeKind::Event;

fn int(g: &Graph, n: NodeId, name: &str) -> Option<u64> {
    match g.attr(n, g.types.get(name)?) {
        Some(Value::Int(i)) => u64::try_from(i).ok(),
        _ => None,
    }
}

/// Whether node `n` is current (C6), for any kind: nothing supersedes it (no incoming `version_of` from a node the
/// cycle did not reject). A node never superseded (a Token, an unedited mention) is current; a
/// superseded one is not, and keeps what it held for reads as of its time.  A node the cycle's goal test rejected (`crate::cycle::REJECTED`, kept as evidence) is never
/// current, and as a successor it supersedes nothing. The one definition that every eligibility check
/// and every chain of versions uses.
pub fn is_current(g: &Graph, n: NodeId) -> bool {
    not_current(g, n).is_none()
}

/// Why a node is not current ([`not_current`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotCurrentCause {
    /// It is not a node of the graph.
    Absent,
    /// The cycle's goal test rejected it.
    Rejected,
    /// A later version of its relation supersedes it: it keeps what it held, as history.
    Superseded,
}

impl std::fmt::Display for NotCurrentCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NotCurrentCause::Absent => "absent",
            NotCurrentCause::Rejected => "rejected",
            NotCurrentCause::Superseded => "superseded",
        })
    }
}

/// Why node `n` is not current, `None` when it is ([`is_current`]).
pub fn not_current(g: &Graph, n: NodeId) -> Option<NotCurrentCause> {
    not_current_charged(g, n, |_| Ok::<_, std::convert::Infallible>(())).unwrap()
}

pub(crate) fn not_current_charged<E>(
    g: &Graph,
    n: NodeId,
    visit: impl FnMut(u64) -> Result<(), E>,
) -> Result<Option<NotCurrentCause>, E> {
    Ok(if g.kind(n).is_none() {
        Some(NotCurrentCause::Absent)
    } else if crate::cycle::is_rejected(g, n) {
        Some(NotCurrentCause::Rejected)
    } else {
        superseded_charged(g, n, visit)?.then_some(NotCurrentCause::Superseded)
    })
}

/// Whether a version of `n`'s own relation, not rejected by the cycle, supersedes `n` (an incoming `version_of`).
/// A `version_of` from any other node (a stray Goal, another holder's or another relation's version) supersedes
/// nothing: it is not part of this relation's chain.
fn superseded_charged<E>(
    g: &Graph,
    n: NodeId,
    mut visit: impl FnMut(u64) -> Result<(), E>,
) -> Result<bool, E> {
    if let Some(r) = g.types.get(VERSION_OF) {
        // Charge the index lookup, including a miss. Every returned
        // source then pays separately before we inspect its relation.
        visit(0)?;
        let mut sources = g.arrivals(n).sources(r);
        for _ in 0..sources.len() {
            visit(0)?;
            let s = sources.next().expect("exact incoming length");
            if !crate::cycle::is_rejected(g, s) && same_relation(g, s, n, &mut visit)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether `a` and `b` are versions of one relation: the same kind, the same holders (`state_of`; none for a
/// mention) and the same relation attribute (none for a mention).
fn same_relation<E>(
    g: &Graph,
    a: NodeId,
    b: NodeId,
    visit: &mut impl FnMut(u64) -> Result<(), E>,
) -> Result<bool, E> {
    let relation = |n: NodeId| g.types.get(RELATION).and_then(|t| g.attr(n, t));
    if g.kind(a) != g.kind(b) || relation(a) != relation(b) {
        return Ok(false);
    }
    let Some(of) = g.types.get(STATE_OF) else {
        return Ok(true);
    };
    let mut sets = [BTreeSet::new(), BTreeSet::new()];
    let mut held = 0;
    for (n, set) in [a, b].into_iter().zip(&mut sets) {
        for e in g.outgoing(n).visits([Some(of)], 0) {
            let Some(e) = e else {
                visit(held)?;
                continue;
            };
            let new = !set.contains(&e.dst);
            held += u64::from(new);
            visit(held)?;
            if new {
                set.insert(e.dst);
            }
        }
    }
    Ok(sets[0] == sets[1])
}

/// A relation's identity (C2): the interned type of its name (`identity`), stored as a
/// version's [`names::RELATION`] attribute. Declared by the stage that owns the relation, never by a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RelationKey(pub TypeId);

/// Interns the cycle's identity relation: the one place a versioned relation enters the type table. Idempotent.
pub(crate) fn declare_identity(
    g: &mut crate::state::TypedWrite<'_>,
) -> Result<(), crate::state::StateError> {
    g.intern(crate::cycle::selection::names::IDENTITY).map(|_| ())
}

/// Interns the names that every version chain is made of, so that no later write of a version adds one.
pub(crate) fn declare_chain(
    g: &mut crate::state::TypedWrite<'_>,
) -> Result<(), crate::state::StateError> {
    for name in [RELATION, STATE_OF, VERSION_OF] {
        g.intern(name)?;
    }
    Ok(())
}

/// Version `v`'s relation: its [`names::RELATION`] attribute, a declared relation's interned type. The one reader
/// of a version's relation. Refused: no relation, or a value that is not an interned type.
pub fn relation(g: &Graph, v: NodeId) -> Result<RelationKey, VersionError> {
    let id = int(g, v, RELATION).ok_or(VersionError::NoRelation)?;
    let t = TypeId::try_from(id).map_err(|_| VersionError::NoRelation)?;
    if usize::from(t) >= g.types.len() || g.types.name(t) != crate::cycle::selection::names::IDENTITY {
        return Err(VersionError::NoRelation);
    }
    Ok(RelationKey(t))
}

/// Why a node's value could not be read: its form is malformed (typed; never read as empty).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionError {
    /// A relation's versions exist but none is current.
    NoCurrent,
    /// More than one current version: branched, never resolved by a guess.
    Branched,
    /// A version superseding more than one predecessor.
    SeveralPredecessors,
    /// A predecessor that is not a version of the same relation.
    ForeignPredecessor,
    /// A chain that returns to a version it has passed.
    Loop,
    /// No relation attribute, or one that is not a declared relation.
    NoRelation,
}

impl std::fmt::Display for VersionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VersionError::NoCurrent => "a relation with versions and no current one",
            VersionError::Branched => "a relation with two current versions",
            VersionError::SeveralPredecessors => "a version that supersedes two",
            VersionError::ForeignPredecessor => "a version that supersedes another relation's",
            VersionError::Loop => "a version chain that loops",
            VersionError::NoRelation => "a version without a declared relation",
        })
    }
}

impl std::error::Error for VersionError {}

pub(crate) fn current_of_checked<E>(
    g: &Graph,
    members: impl IntoIterator<Item = NodeId>,
    mut visit: impl FnMut(u64) -> Result<(), E>,
    error: impl Fn(VersionError) -> E,
) -> Result<Option<NodeId>, E> {
    let mut any = false;
    let mut head = None;
    for v in members {
        if crate::cycle::is_rejected(g, v) {
            continue;
        }
        any = true;
        if !superseded_charged(g, v, &mut visit)? && head.replace(v).is_some() {
            return Err(error(VersionError::Branched));
        }
    }
    if any && head.is_none() {
        return Err(error(VersionError::NoCurrent));
    }
    // An unrejected version without a successor is current.
    Ok(head.filter(|&v| g.kind(v).is_some()))
}

/// The chain from `from` back through `version_of`, newest first (empty for `None`). Every predecessor must
/// satisfy `belongs` (a version of the same relation); refused when a version supersedes two, a predecessor is
/// foreign, or the chain loops. The one chain walk.
pub fn history(
    g: &Graph,
    from: Option<NodeId>,
    belongs: impl Fn(NodeId) -> bool,
) -> Result<Vec<NodeId>, VersionError> {
    history_checked(g, from, belongs, |_, _| Ok(()), |e| e)
}

pub(crate) fn history_checked<E>(
    g: &Graph,
    from: Option<NodeId>,
    belongs: impl Fn(NodeId) -> bool,
    mut visit: impl FnMut(NodeId, u64) -> Result<(), E>,
    error: impl Fn(VersionError) -> E,
) -> Result<Vec<NodeId>, E> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut at = from;
    let predecessor = g.types.get(VERSION_OF);
    while let Some(v) = at {
        visit(v, out.len() as u64 + 1)?;
        if !seen.insert(v) {
            return Err(error(VersionError::Loop));
        }
        if !out.is_empty() && !belongs(v) {
            return Err(error(VersionError::ForeignPredecessor));
        }
        out.push(v);
        let mut previous = predecessor.into_iter().flat_map(|t| g.outgoing(v).of(t));
        at = previous.next().map(|link| link.dst);
        if previous.next().is_some() {
            return Err(error(VersionError::SeveralPredecessors));
        }
    }
    Ok(out)
}

/// The write that makes `new` supersede `old` (C2, for any kind): one edge `new --version_of--> old`, nothing else.
/// `old` keeps every edge and attribute, so what was read from it stays reachable; it is no longer current
/// ([`is_current`]). Goes in the same write list as the writes that create `new` (all or nothing).
pub fn supersede(old: Place, new: Place) -> GraphWrite {
    GraphWrite::Edge {
        from: new,
        relation: VERSION_OF.into(),
        to: old,
        weight: 1.0,
    }
}

