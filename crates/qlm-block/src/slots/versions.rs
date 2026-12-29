//! **Versioned slot relations as version nodes** (C2, unification plan S1). Each stated value of a (holder, slot
//! class) is a **version node**; superseded versions stay on the graph, and as-of reads walk their chain.
//!
//! A version node `v` ([`VERSION_KIND`]) of holder `h`'s slot `class`:
//! - `v --state_of--> h` (the same relation as an entity's state chain, [`crate::effects`]);
//! - attribute [`names::RELATION`] = `class`, attribute [`names::REVISION`] = its exact revision, the recency clock
//!   (an attribute, never an edge weight: LI-8);
//! - `v --value_of--> target` while it holds a value;
//! - `v --version_of--> u`, the version it supersedes (none for the first).
//!
//! The holder points at its newest version with the slot edge `h --slot/<class>--> v` (weight: confidence, 1 for
//! a stated value). The chain from that head is the whole history, newest first, in **chain order** (the order of
//! the writes; revisions do not decrease along an observed chain, and an intervention keeps the revision it is given).
//!
//! **Every edit supersedes** ([`SlotView::plan_binding`], [`SlotView::plan_clear`]): the new head is a version that
//! holds a value (a set, a move's target) or none (a clear, a move's source: retired for
//! [`RetirementReason::Intervention`]). The old head keeps its value and is read as of its revision. What was
//! derived from it is no longer eligible, for the cause [`NotCurrentCause::Superseded`].
//!
//! **Retirement** marks a version with [`names::RETIRED`] (its [`RetirementReason`]) and an optional
//! `retired_at` edge to the observation Token. A retired version holds no value: the span budget removes its
//! `value_of` edge, a clearing version never had one. The node and its place in the chain
//! stay, so an as-of read of its revision answers [`Visibility::Retired`] and never falls back to an older value.
//! A retired version is not current ([`is_current`]), so nothing current may depend on it (C6).
//!
//! **Dependencies** are `derived_from` edges from a consumer straight to the version it read
//! ([`super::retention`]); the span budget never retires a pinned version, and no edit retires one that held a value.
//!
//! Every write is a write list applied by [`crate::cycle::apply_writes`] (all or nothing).

use super::{
    relation as slot_relation_name,
    retention::{Again, RetirementReason},
    SlotView, SlotWriteError, Visibility,
};
use crate::cycle::{apply_writes, selection::Visit, GraphWrite, Place};
use crate::effects::state::names::{STATE_OF, VERSION_OF};
use crate::state::{Graph, Mode, NodeKind, Provenance};
use crate::state::{NodeId, TypeId};
use qlm_alu::Value;
use std::collections::BTreeSet;

/// The graph names of version nodes.
pub mod names {
    /// Version node → the value it holds (absent once retired).
    pub const VALUE_OF: &str = "value_of";
    /// A version node's exact revision (its recency clock).
    pub const REVISION: &str = "revision";
    /// A version node's relation: its slot class.
    pub const RELATION: &str = "relation";
    /// A retired version node's [`super::RetirementReason`] code.
    pub const RETIRED: &str = "retired";
    /// Retired version node → the Token whose observation retired it.
    pub const RETIRED_AT: &str = "retired_at";
    /// The relation of an entity's state (its count, [`crate::effects`]).
    pub const ENTITY_STATE: &str = "state/count";
}
use names::{RELATION, RETIRED, RETIRED_AT, REVISION, VALUE_OF};

/// The kind of a version node: a stated relation is an event of the text (or of an intervention).
pub const VERSION_KIND: NodeKind = NodeKind::Event;

/// The edges a version node holds at most: its holder, value, predecessor and retirement.
pub const VERSION_EDGES: usize = 4;

/// An occurrence is scoped to this graph and identified by source, class
/// and revision. A new revision can legitimately repeat the same target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub source: NodeId,
    pub class: u32,
    pub target: NodeId,
    pub revision: u64,
}

/// One version of a chain, as read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Version {
    pub(crate) node: NodeId,
    pub(crate) revision: u64,
    /// The value held; None once retired.
    pub(crate) target: Option<NodeId>,
    /// Why and where it was retired.
    pub(crate) retired: Option<(RetirementReason, Option<NodeId>)>,
}

/// How a new version makes room ([`SlotView::plan_binding`]).
pub(crate) enum Retain<'p> {
    /// An explicit binding: at most `max` live versions, refused at the bound; revisions must increase.
    Hard(usize),
    /// The span policy: at most `max` live versions; at the bound a version no dependency pins is retired for
    /// the budget: the oldest restated one, else the oldest ([`SlotView::victim`]). Revisions must increase.
    /// Equality requires the actual head to be among the versions this operation can restate.
    Span {
        max: usize,
        pins: &'p super::Pins,
        restate: &'p [NodeId],
        /// The restated head is the writing request's own last effect, which this write replaces.
        again: bool,
        /// Debits each link read to choose the version that goes. A slot with room reads none.
        charge: &'p mut Visit<'p>,
    },
}

/// The `at`-th node a write list adds, and the count a list has added so far ([`GraphWrite::Node`]).
pub(crate) fn nodes_added(list: &[GraphWrite]) -> usize {
    list.iter()
        .filter(|w| matches!(w, GraphWrite::Node { .. }))
        .count()
}

fn int(g: &Graph, n: NodeId, name: &str) -> Option<u64> {
    match g.attr(n, g.types.get(name)?) {
        Some(Value::Int(i)) => u64::try_from(i).ok(),
        _ => None,
    }
}

/// A functional relation needs only the first destination and a
/// duplicate flag, including when both edges name the same node.
#[derive(Clone, Copy)]
enum Target {
    Absent,
    One(NodeId),
    Several,
}

fn inspect<const N: usize, E>(
    g: &Graph,
    n: NodeId,
    names: [&str; N],
    mut visit: impl FnMut() -> Result<(), E>,
) -> Result<[Target; N], E> {
    let types = names.map(|name| g.types.get(name));
    let mut result = [Target::Absent; N];
    if types.iter().all(Option::is_none) {
        return Ok(result);
    }
    for (rel, field) in types.into_iter().zip(&mut result) {
        let Some(rel) = rel else { continue };
        let mut links = g.outgoing(n).of(rel);
        // A missing field still costs a lookup. Two occurrences prove
        // ambiguity even if both edges have the same endpoint.
        for _ in 0..links.len().clamp(1, 2) {
            visit()?;
            let Some(link) = links.next() else { break };
            *field = match *field {
                Target::Absent => Target::One(link.dst),
                _ => Target::Several,
            };
        }
    }
    Ok(result)
}

fn target(g: &Graph, n: NodeId, name: &str) -> Target {
    inspect(g, n, [name], || Ok::<_, std::convert::Infallible>(())).unwrap()[0]
}

fn slot_type(g: &Graph, v: NodeId) -> bool {
    g.kind(v) == Some(VERSION_KIND)
        && relation(g, v).is_ok_and(|k| g.types.name(k.0).starts_with(super::SLOT_PREFIX))
}

/// Whether `v` is a version node: of [`VERSION_KIND`], with a relation attribute and a holder.
pub fn is_version(g: &Graph, v: NodeId) -> bool {
    slot_holder(g, v, || Ok::<_, std::convert::Infallible>(()))
        .unwrap()
        .is_some()
}

/// A slot version has exactly one holder. Visit misses too, and refuse
/// even duplicate links to the same holder without allocating a list.
pub(super) fn slot_holder<E>(
    g: &Graph,
    v: NodeId,
    visit: impl FnMut() -> Result<(), E>,
) -> Result<Option<NodeId>, E> {
    if !slot_type(g, v) {
        return Ok(None);
    }
    Ok(match inspect(g, v, [STATE_OF], visit)? {
        [Target::One(h)] => Some(h),
        _ => None,
    })
}

/// Whether node `n` is current (C6), for any kind: nothing supersedes it (no incoming `version_of` from a node the
/// cycle did not reject) and it was not retired. A node never superseded (a Token, an unedited mention) is current; a
/// superseded one is not, and keeps what it held for reads as of its time. A slot's head version is its only version
/// without a successor. A node the cycle's goal test rejected (`crate::cycle::REJECTED`, kept as evidence) is never
/// current, and as a successor it supersedes nothing, as an effect state's rejected step never did. The one definition every eligibility check and
/// every state chain uses.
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
    /// It was retired: it holds no value.
    Retired,
    /// A later version of its relation supersedes it: it keeps what it held, as history.
    Superseded,
}

impl std::fmt::Display for NotCurrentCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NotCurrentCause::Absent => "absent",
            NotCurrentCause::Rejected => "rejected",
            NotCurrentCause::Retired => "retired",
            NotCurrentCause::Superseded => "superseded",
        })
    }
}

/// Why node `n` is not current, `None` when it is ([`is_current`]). A version both retired and superseded is
/// [`NotCurrentCause::Retired`]: its value is gone.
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
    } else if is_retired(g, n) {
        Some(NotCurrentCause::Retired)
    } else {
        superseded_charged(g, n, visit)?.then_some(NotCurrentCause::Superseded)
    })
}

/// Whether a version of `n`'s own relation, not rejected by the cycle, supersedes `n` (an incoming `version_of`).
/// A `version_of` from any other node (a stray Goal, another holder's or another relation's version) supersedes
/// nothing: it is not part of this relation's chain.
fn superseded(g: &Graph, n: NodeId) -> bool {
    superseded_charged(g, n, |_| Ok::<_, std::convert::Infallible>(())).unwrap()
}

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
/// mention) and the same relation attribute (none for an entity's state).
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

/// Whether `n` carries a `retired` attribute.
pub(crate) fn is_retired(g: &Graph, n: NodeId) -> bool {
    (g.types.get(RETIRED)).is_some_and(|t| g.attr(n, t).is_some())
}

/// A relation's identity (C2): the interned type of its name (`slot/<class>`, [`names::ENTITY_STATE`]), stored as a
/// version's [`names::RELATION`] attribute. Declared by the stage that owns the relation, never by a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RelationKey(pub TypeId);

/// The relations a stage declares (model data: a checkpoint's slot tables, the effect stage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declared {
    /// `slot/0` .. `slot/<n - 1>`: the slot read's classes.
    SlotClasses(u32),
    /// An entity's state, [`names::ENTITY_STATE`].
    EntityState,
    /// Built-in identity relation of the cycle.
    Identity,
}

/// Interns the relations `declared` (the one place a relation enters the type table): called when a stage, session
/// or reconstruction is built. Idempotent.
pub fn declare_relations(g: &mut Graph, declared: &[Declared]) {
    declare_in(&mut crate::state::TypedWrite::direct(g), declared)
        .expect("untracked type declaration");
}

pub(crate) fn declare_in(
    g: &mut crate::state::TypedWrite<'_>,
    declared: &[Declared],
) -> Result<(), crate::state::StateError> {
    for d in declared {
        match *d {
            Declared::SlotClasses(n) => {
                for c in 0..n {
                    g.intern(&slot_relation_name(c))?;
                }
            }
            Declared::Identity => {
                g.intern(crate::cycle::selection::names::IDENTITY)?;
            }
            Declared::EntityState => {
                g.intern(names::ENTITY_STATE)?;
            }
        }
    }
    Ok(())
}

/// The key of slot `class`, if the stage declared it.
pub fn slot_key(g: &Graph, class: u32) -> Option<RelationKey> {
    g.types.get(&slot_relation_name(class)).map(RelationKey)
}

/// The key of an entity's state, if declared.
pub fn entity_state_key(g: &Graph) -> Option<RelationKey> {
    g.types.get(names::ENTITY_STATE).map(RelationKey)
}

/// Version `v`'s relation: its [`names::RELATION`] attribute, a declared relation's interned type. The one reader
/// of a version's relation. Refused: no relation, or a value that is not an interned type.
pub fn relation(g: &Graph, v: NodeId) -> Result<RelationKey, VersionError> {
    let id = int(g, v, RELATION).ok_or(VersionError::NoRelation)?;
    let t = TypeId::try_from(id).map_err(|_| VersionError::NoRelation)?;
    if usize::from(t) >= g.types.len() || !is_declared_name(g.types.name(t)) {
        return Err(VersionError::NoRelation);
    }
    Ok(RelationKey(t))
}

/// Whether `name` is a relation [`declare_relations`] interns: the canonical name of a slot class (`slot/<c>`,
/// interned only by declaration: a write of an undeclared class is refused) or [`names::ENTITY_STATE`]. Any other
/// interned type (a row, an edge type) is not a relation.
fn is_declared_name(name: &str) -> bool {
    let slot = (name.strip_prefix(super::SLOT_PREFIX))
        .and_then(|c| c.parse::<u32>().ok())
        .is_some_and(|c| slot_relation_name(c) == name);
    slot || name == names::ENTITY_STATE || name == crate::cycle::selection::names::IDENTITY
}

/// The attribute write of a version's relation.
fn relation_attr(at: Place, key: RelationKey) -> GraphWrite {
    GraphWrite::Attr {
        at,
        name: RELATION.into(),
        value: Value::Int(key.0.into()),
    }
}

/// What a version holds (C2): one accessor for every value form, so no caller branches on how a relation stores its
/// value. A slot's version holds a node (`value_of`), an entity's state an exact value or the `unknown` mark.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VersionValue {
    /// `v --value_of--> node`.
    Node(NodeId),
    /// An exact value attribute (an entity's count).
    Exact(Value),
    /// Marked unknown: the value was destroyed or never given.
    Unknown,
}

/// Why a node's value could not be read: its form is malformed (typed; never read as empty).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionError {
    /// Not retired and holding no value.
    NoValue,
    /// More than one value form, or more than one `value_of` edge.
    SeveralValues,
    /// An `unknown` mark other than `true`.
    BadUnknown,
    /// Retired, yet still holding a value.
    HeldAfterRetirement,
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
            VersionError::NoValue => "a version that holds no value",
            VersionError::SeveralValues => "a version that holds more than one value",
            VersionError::BadUnknown => "a version whose unknown mark is not true",
            VersionError::HeldAfterRetirement => "a retired version that still holds a value",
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

/// What version `v` holds: `None` once retired (it keeps its node and revision, not its value). The one reader of
/// a version's value (slots and entity state). Typed refusal for a malformed form.
pub fn value(g: &Graph, v: NodeId) -> Result<Option<VersionValue>, VersionError> {
    value_from(g, v, target(g, v, VALUE_OF))
}

fn value_from(g: &Graph, v: NodeId, nodes: Target) -> Result<Option<VersionValue>, VersionError> {
    let exact = (g.types.get(crate::quantity::graph::names::VALUE)).and_then(|t| g.attr(v, t));
    let unknown = (g.types.get(crate::effects::state::names::UNKNOWN)).and_then(|t| g.attr(v, t));
    let held = usize::from(!matches!(nodes, Target::Absent))
        + usize::from(exact.is_some())
        + usize::from(unknown.is_some());
    let retired = (g.types.get(RETIRED)).is_some_and(|t| g.attr(v, t).is_some());
    if retired {
        return if held == 0 {
            Ok(None)
        } else {
            Err(VersionError::HeldAfterRetirement)
        };
    }
    match (held, nodes, exact, unknown) {
        (0, ..) => Err(VersionError::NoValue),
        (1, Target::One(n), None, None) => Ok(Some(VersionValue::Node(n))),
        (1, Target::Absent, Some(x), None) => Ok(Some(VersionValue::Exact(x.clone()))),
        (1, Target::Absent, None, Some(Value::Bool(true))) => Ok(Some(VersionValue::Unknown)),
        (1, Target::Absent, None, Some(_)) => Err(VersionError::BadUnknown),
        _ => Err(VersionError::SeveralValues),
    }
}

/// The current version of one relation (C2/C6): `members` are its versions (one holder's, one relation). Currency is
/// derived, never stored: the one member nothing supersedes, when it is not retired (then [`is_current`]). `None`:
/// no versions, or the newest is retired (the relation was cleared; its history stays). A member the cycle rejected
/// is evidence, not a version, and is passed over. Refused: versions of which every one is superseded
/// ([`VersionError::NoCurrent`]), or two unsuperseded ([`VersionError::Branched`]: hypothetical histories are
/// kept apart, never resolved here). A head edge, where a
/// relation has one, is an address and must agree with this; it is never a second currency.
pub fn current_of(g: &Graph, members: &[NodeId]) -> Result<Option<NodeId>, VersionError> {
    current_of_checked(g, members.iter().copied(), |_| Ok(()), |e| e)
}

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
    // An unrejected version without a successor is current unless retired.
    Ok(head.filter(|&v| g.kind(v).is_some() && !is_retired(g, v)))
}

/// The chain from `from` back through `version_of`, newest first (empty for `None`). Every predecessor must
/// satisfy `belongs` (a version of the same relation); refused when a version supersedes two, a predecessor is
/// foreign, or the chain loops. The one chain walk (slots and entity state).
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

impl SlotView<'_> {
    pub(crate) fn endpoint(&self, n: NodeId) -> Result<(), SlotWriteError> {
        if self.g.kind(n) != Some(NodeKind::Entity) || self.word(n).is_none() {
            return Err(SlotWriteError::NotEntity(n));
        }
        Ok(())
    }

    /// The value and revision a slot edge's version holds now: None for a retired version. Refused for a slot
    /// edge that does not lead to a version node with one value (a malformed memory).
    pub(crate) fn held(&self, v: NodeId) -> Result<Option<(NodeId, u64)>, SlotWriteError> {
        self.held_charged(v, || Ok(()))
    }
    pub(super) fn held_charged(
        &self,
        v: NodeId,
        visit: impl FnMut() -> Result<(), SlotWriteError>,
    ) -> Result<Option<(NodeId, u64)>, SlotWriteError> {
        self.held_projected(v, None, None, visit)
    }

    pub(super) fn held_projected(
        &self,
        v: NodeId,
        mut rows: Option<&mut crate::reads::walk::NumberedRows<'_>>,
        proved: Option<NodeId>,
        mut visit: impl FnMut() -> Result<(), SlotWriteError>,
    ) -> Result<Option<(NodeId, u64)>, SlotWriteError> {
        if !slot_type(self.g, v) {
            return Err(SlotWriteError::Incomplete);
        }
        let nodes = if let Some(dst) = proved {
            Target::One(dst)
        } else {
            let [owner] = inspect(self.g, v, [STATE_OF], &mut visit)?;
            let nodes = match (&mut rows, self.g.types.get(VALUE_OF)) {
                (Some(rows), Some(rel)) => {
                    visit()?;
                    // Preserve clock and retirement error precedence. This node
                    // was checked above and the rows belong to this graph.
                    match rows.functional(self.g, v, rel) {
                        Ok(Some(edge)) => Target::One(edge.dst),
                        Ok(None) => Target::Absent,
                        Err(_) => Target::Several,
                    }
                }
                _ => inspect(self.g, v, [VALUE_OF], visit)?[0],
            };
            if !matches!(owner, Target::One(_)) {
                return Err(SlotWriteError::Incomplete);
            }
            nodes
        };
        let revision = match rows {
            Some(rows) => rows
                .clock(
                    self.g,
                    v,
                    self.g.types.get(REVISION).ok_or(SlotWriteError::Clock)?,
                )
                .map_err(|_| SlotWriteError::Clock)?,
            None => int(self.g, v, REVISION).ok_or(SlotWriteError::Clock)?,
        };
        match value_from(self.g, v, nodes) {
            Ok(None) => Ok(None),
            Ok(Some(VersionValue::Node(t))) => Ok(Some((t, revision))),
            // a slot holds an entity: an exact value or an unknown mark is not a slot's form
            Ok(Some(VersionValue::Exact(_) | VersionValue::Unknown)) => {
                Err(SlotWriteError::Incomplete)
            }
            Err(VersionError::HeldAfterRetirement) => Err(SlotWriteError::Tombstone),
            Err(_) => Err(SlotWriteError::Incomplete),
        }
    }

    /// The version chain of `source`'s slot `class`, newest first (empty: never bound). Refused when the head is
    /// not unique, a version is malformed or belongs to another holder or class, the chain loops, or a version of
    /// the slot is not on the chain.
    pub(crate) fn chain(&self, source: NodeId, class: u32) -> Result<Vec<Version>, SlotWriteError> {
        self.endpoint(source)?;
        let canonical = slot_relation_name(class);
        // Walk accepts any parseable numeric suffix. Never let an alias
        // override the active edge while a snapshot sees a different fact.
        for e in self.g.outgoing(source).as_slice() {
            let name = self.g.types.name(e.rel);
            if name != canonical
                && name
                    .strip_prefix(super::SLOT_PREFIX)
                    .and_then(|s| s.parse::<u32>().ok())
                    == Some(class)
            {
                return Err(SlotWriteError::Shadowed);
            }
        }
        let key = slot_key(self.g, class).ok_or(SlotWriteError::Undeclared { class })?;
        let of_slot = |v: NodeId| relation(self.g, v) == Ok(key);
        let members: BTreeSet<NodeId> = (self.g.types.get(STATE_OF))
            .map(|t| self.g.incoming(source, t))
            .unwrap_or_default()
            .into_iter()
            .filter(|&v| self.g.kind(v) == Some(VERSION_KIND) && of_slot(v))
            .collect();
        let head = match target(self.g, source, &canonical) {
            Target::Absent if members.is_empty() => return Ok(vec![]),
            Target::One(v) if members.contains(&v) => v,
            _ => return Err(SlotWriteError::Incomplete),
        };
        let walked = history(self.g, Some(head), |u| members.contains(&u))
            .map_err(|_| SlotWriteError::Incomplete)?;
        // the head is an address: it must agree with the relation's derived currency (C2): the current version, or
        // a retired newest version when the slot was cleared
        let listed: Vec<NodeId> = members.iter().copied().collect();
        let derived = current_of(self.g, &listed);
        if derived != Ok(Some(head).filter(|&h| is_current(self.g, h))) || superseded(self.g, head)
        {
            return Err(SlotWriteError::Incomplete);
        }
        let mut out = Vec::new();
        for &v in &walked {
            let revision = int(self.g, v, REVISION)
                .filter(|&r| r > 0)
                .ok_or(SlotWriteError::Clock)?;
            let (target, retired) = match int(self.g, v, RETIRED) {
                None => {
                    let t = self
                        .held(v)?
                        .map(|h| h.0)
                        .ok_or(SlotWriteError::Incomplete)?;
                    self.endpoint(t)?;
                    if t == source {
                        return Err(SlotWriteError::SelfBinding);
                    }
                    (Some(t), None)
                }
                Some(code) => {
                    let reason =
                        RetirementReason::from_code(code).ok_or(SlotWriteError::Tombstone)?;
                    let at_token = match target(self.g, v, RETIRED_AT) {
                        Target::Absent => None,
                        Target::One(t) if self.g.kind(t) == Some(NodeKind::Token) => Some(t),
                        _ => return Err(SlotWriteError::Tombstone),
                    };
                    if value(self.g, v) != Ok(None) {
                        return Err(SlotWriteError::Tombstone);
                    }
                    (None, Some((reason, at_token)))
                }
            };
            out.push(Version {
                node: v,
                revision,
                target,
                retired,
            });
        }
        if walked.len() != members.len() {
            return Err(SlotWriteError::Incomplete);
        }
        Ok(out)
    }

    /// Latest version no later than an inclusive revision. Reject damaged
    /// histories and retired occurrences: what they held cannot be claimed.
    pub fn binding_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Option<Binding>, SlotWriteError> {
        match self.visibility_at(source, class, at)? {
            Visibility::Absent => Ok(None),
            Visibility::Live(b) => Ok(Some(b)),
            Visibility::Retired { revision, .. } => Err(SlotWriteError::Retired { revision }),
        }
    }

    /// The newest version (in chain order) no later than the snapshot, retired ones included. Never falls back
    /// across a retired version. An as-of read is history: it never asks whether the version is current.
    pub fn visibility_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Visibility, SlotWriteError> {
        let chain = self.chain(source, class)?;
        Ok(match chain.into_iter().find(|v| v.revision <= at) {
            None => Visibility::Absent,
            Some(Version {
                target: Some(target),
                revision,
                ..
            }) => Visibility::Live(Binding {
                source,
                class,
                target,
                revision,
            }),
            Some(Version {
                revision,
                retired: Some((reason, at_token)),
                ..
            }) => Visibility::Retired {
                source,
                class,
                revision,
                at_token,
                reason,
            },
            Some(_) => return Err(SlotWriteError::Incomplete),
        })
    }

    /// The version node `source`'s slot `class` held at revision `at` (retired or not): what a dependency on that
    /// occurrence points at.
    pub fn version_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Option<NodeId>, SlotWriteError> {
        Ok((self.chain(source, class)?.into_iter())
            .find(|v| v.revision <= at)
            .map(|v| v.node))
    }
}

/// Apply a resolved binding immediately. Revisions must increase per
/// (source,class). The caller declares the maximum retained occurrences.
/// Refuse over budget before changing anything. Use one graph
/// snapshot throughout. Revisions are also recency clocks, so use a
/// common time scale across classes. Raw graph mutations bypass these guarantees.
/// Node ids are not portable between reconstructions.
pub fn commit_binding(
    g: &mut Graph,
    next: Binding,
    max_versions: usize,
) -> Result<(), SlotWriteError> {
    let Binding {
        source,
        class,
        target,
        revision,
    } = next;
    let view = SlotView::of(g);
    view.endpoint(source)?;
    view.endpoint(target)?;
    let writes = view.plan_binding(
        Place::Node(source),
        Some(source),
        class,
        Place::Node(target),
        Retain::Hard(max_versions),
        BindingWrite {
            revision,
            new: 0,
            observed_at: None,
            provenance: Provenance {
                mode: Mode::Supplied,
                by: None,
                op: BINDING.into(),
            },
        },
    )?;
    apply_writes(g, None, &writes)?;
    Ok(())
}

/// The provenance op of a version node an explicit binding wrote.
pub const BINDING: &str = "slot.binding";

/// Where a planned binding is written: the index its version node takes in the list (the list's
/// [`nodes_added`] so far), the observation that retires a version (None outside a push) and the version
/// node's provenance.
pub(crate) struct BindingWrite {
    /// The version's exact revision (its clock).
    pub(crate) revision: u64,
    pub(crate) new: usize,
    pub(crate) observed_at: Option<Place>,
    pub(crate) provenance: Provenance,
}

/// Only a slot plan can authorise a version that holds no value.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotRetirement {
    version: Place,
    reason: RetirementReason,
}

impl SlotRetirement {
    pub(crate) fn parts(&self) -> (&Place, RetirementReason) {
        (&self.version, self.reason)
    }
    /// The same retirement of the version at `version` (a list joined into another).
    pub(crate) fn at(&self, version: Place) -> Self {
        SlotRetirement {
            version,
            reason: self.reason,
        }
    }
}

impl SlotView<'_> {
    /// The writes that empty `source`'s slot `class` at `at.revision`, for an intervention: a new version that holds
    /// no value supersedes the one held, which keeps its value as history. Refused for a slot that holds nothing
    /// ([`SlotWriteError::Incomplete`]) and a revision before the newest version's.
    pub(crate) fn plan_clear(
        &self,
        source: NodeId,
        class: u32,
        at: BindingWrite,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let head = (self.chain(source, class)?.into_iter().next())
            .filter(|v| v.target.is_some())
            .ok_or(SlotWriteError::Incomplete)?;
        if at.revision < head.revision {
            return Err(SlotWriteError::Revision);
        }
        self.new_head(Place::Node(source), class, Some(head.node), None, at)
    }

    /// The writes of a new version of `from`'s slot `class` holding `to` at `at.revision`: room made under
    /// `retain` (refused before anything is written), the version node, its holder, value, predecessor and
    /// attributes, and the slot edge moved to it. `existing`: `from`'s node when it is on the graph already.
    /// Every binding is planned here, so this is where one of an Entity to itself is refused.
    pub(crate) fn plan_binding(
        &self,
        from: Place,
        existing: Option<NodeId>,
        class: u32,
        to: Place,
        retain: Retain<'_>,
        at: BindingWrite,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        if from == to {
            return Err(SlotWriteError::SelfBinding);
        }
        let revision = at.revision;
        let chain = match existing {
            Some(source) => self.chain(source, class)?,
            None => vec![],
        };
        let live = chain.iter().filter(|v| v.target.is_some()).count();
        let current = chain.first().map(|v| v.node);
        let newest = chain.first().map(|v| v.revision);
        let (max, span, restate, again) = match retain {
            Retain::Hard(max) => (max, None, false, false),
            Retain::Span {
                max,
                pins,
                restate,
                again,
                charge,
            } => (
                max,
                Some((pins, charge)),
                current.is_some_and(|v| restate.contains(&v)),
                again,
            ),
        };
        let follows = |r: u64| if restate { revision >= r } else { revision > r };
        if revision == 0 || newest.is_some_and(|r| !follows(r)) {
            return Err(SlotWriteError::Revision);
        }
        if live > max || (live == max && (span.is_none() || max == 0)) {
            return Err(SlotWriteError::Bound { limit: max });
        }
        let mut writes = Vec::new();
        if live == max {
            let (Some(source), Some((pins, charge))) = (existing, span) else {
                return Err(SlotWriteError::Bound { limit: max });
            };
            let again = again && restate && newest == Some(revision);
            let again = again.then(|| match &to {
                Place::Node(t) if chain[0].target == Some(*t) => Again::Unchanged,
                _ => Again::Corrected,
            });
            let victim = self.victim((source, class), &chain, max, pins, again, charge)?;
            writes.push(GraphWrite::RetireSlot(SlotRetirement {
                version: Place::Node(victim),
                reason: RetirementReason::VersionBudget,
            }));
            if let Some(t) = &at.observed_at {
                writes.push(GraphWrite::Edge {
                    from: Place::Node(victim),
                    relation: RETIRED_AT.into(),
                    to: t.clone(),
                    weight: 1.0,
                });
            }
        }
        writes.extend(self.new_head(from, class, current, Some(to), at)?);
        Ok(writes)
    }

    /// The writes of a new version of `from`'s slot `class` that supersedes `current` and takes its place as the
    /// slot's head: it holds `value`, or none (the slot is emptied by an intervention).
    fn new_head(
        &self,
        from: Place,
        class: u32,
        current: Option<NodeId>,
        value: Option<Place>,
        at: BindingWrite,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let mut writes = Vec::new();
        let key = slot_key(self.g, class).ok_or(SlotWriteError::Undeclared { class })?;
        let version = Place::New(at.new);
        writes.push(GraphWrite::Node {
            kind: VERSION_KIND,
            provenance: at.provenance,
        });
        writes.push(relation_attr(version.clone(), key));
        writes.push(GraphWrite::Attr {
            at: version.clone(),
            name: REVISION.into(),
            value: Value::Int(at.revision.into()),
        });
        let edge = |from: Place, relation: &str, to: Place| GraphWrite::Edge {
            from,
            relation: relation.into(),
            to,
            weight: 1.0,
        };
        writes.push(edge(version.clone(), STATE_OF, from.clone()));
        writes.push(match value {
            Some(to) => edge(version.clone(), VALUE_OF, to),
            None => GraphWrite::RetireSlot(SlotRetirement {
                version: version.clone(),
                reason: RetirementReason::Intervention,
            }),
        });
        if let Some(c) = current {
            writes.push(supersede(Place::Node(c), version.clone()));
        }
        // the head moves to the new version; the old one stays on the chain (not an overwrite)
        writes.push(GraphWrite::RemoveEdges {
            from: from.clone(),
            relation: slot_relation_name(class),
        });
        writes.push(edge(from, &slot_relation_name(class), version));
        Ok(writes)
    }
}
