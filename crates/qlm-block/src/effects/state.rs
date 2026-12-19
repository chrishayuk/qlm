//! Versioned entity state on the working graph: how a state is written and how the current one is read.
//!
//! **Representation.** An entity's state is a chain of **state nodes** (`NodeKind::Quantity`), never an
//! attribute of the entity (the entity is not rewritten, so a region can add versions of state that lies
//! outside it). A state node has:
//! - a `state_of` edge to its entity;
//! - either an exact `value` attribute (an integer count), or an `unknown` attribute `Bool(true)` and no value;
//! - a `version_of` edge to the state node it supersedes (none for the entity's first state).
//!
//! The **current** state is the entity's state node that no other state node supersedes (no incoming
//! `version_of`). Absent: the entity has no state node. Two current state nodes are a malformed chain and
//! are refused, never resolved by a guess. Every earlier version stays addressable: follow `version_of`.
//!
//! **Three states, never conflated:** [`State::Absent`] (nothing was ever said), [`State::Unknown`] (the
//! value was destroyed or never given), [`State::Value`]. A false or negated state is out of scope for
//! counts; the natural hook is another mark on the state node beside `unknown` (for example `negated`),
//! read here as a further variant.

use crate::cycle::is_rejected;
use qlm_alu::{BigInt, Value};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Graph, NodeKind, Provenance, StateError};

/// One entity's state as read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Absent,
    Unknown,
    Value(i64),
}

/// The relation and attribute types of effects, interned once per graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectTypes {
    /// A state node's count (the same `value` type as Quantity and Result nodes).
    pub value: TypeId,
    /// A state node marked unknown.
    pub unknown: TypeId,
    /// State node → its entity.
    pub state_of: TypeId,
    /// State node → the state node it supersedes.
    pub version_of: TypeId,
    /// Event → each state node it wrote.
    pub after: TypeId,
    /// Result → each state node a query read (the same `derived_from` as computed results).
    pub derived_from: TypeId,
    /// The event's number `n`, on the Event node.
    pub number: TypeId,
    /// `role:<i>`: Event → the entity bound to role `i`, for `i < roles.len()`.
    pub roles: Vec<TypeId>,
}

/// The names of the effects' types (one constant per name, shared with the reconstruction's authority table).
pub mod names {
    pub const UNKNOWN: &str = "unknown";
    pub const STATE_OF: &str = "state_of";
    pub const VERSION_OF: &str = "version_of";
    pub const AFTER: &str = "after";
    pub const NUMBER: &str = "number";
    /// A role relation's name is this prefix and the role's index.
    pub const ROLE_PREFIX: &str = "role:";
}

impl EffectTypes {
    /// The types, with role relations for effects of up to `max_roles` roles.
    pub fn intern(g: &mut Graph, max_roles: usize) -> EffectTypes {
        EffectTypes {
            value: g.types.id(crate::quantity::graph::names::VALUE),
            unknown: g.types.id(names::UNKNOWN),
            state_of: g.types.id(names::STATE_OF),
            version_of: g.types.id(names::VERSION_OF),
            after: g.types.id(names::AFTER),
            derived_from: g.types.id(crate::quantity::graph::names::DERIVED_FROM),
            number: g.types.id(names::NUMBER),
            roles: (0..max_roles)
                .map(|i| g.types.id(&format!("{}{i}", names::ROLE_PREFIX)))
                .collect(),
        }
    }
}

/// The entity's current state node, if it has one. A state node the cycle's goal test rejected
/// (`crate::cycle::REJECTED`) is not part of the chain: it is never current and supersedes nothing (it stays
/// stored as evidence).
pub fn current_node(
    g: &Graph,
    t: &EffectTypes,
    entity: NodeId,
) -> Result<Option<NodeId>, StateError> {
    if g.kind(entity).is_none() {
        return Err(StateError::NoNode(entity));
    }
    let states: Vec<NodeId> = (g.incoming(entity, t.state_of).into_iter())
        .filter(|&s| !is_rejected(g, s) && !crate::slots::is_version(g, s))
        .collect();
    // only a (kept) state node of the same entity supersedes one: a `version_of` edge from any other node is
    // not part of this entity's chain
    let heads: Vec<NodeId> = (states.iter().copied())
        .filter(|&s| {
            !(g.incoming(s, t.version_of).into_iter())
                .any(|v| is_state_of(g, t, v, entity) && !is_rejected(g, v))
        })
        .collect();
    match heads[..] {
        [] if states.is_empty() => Ok(None),
        [] => Err(StateError::Malformed("a state chain with no current state")),
        [one] => Ok(Some(one)),
        _ => Err(StateError::Malformed("an entity with two current states")),
    }
}

/// Whether `n` is an entity's state version: a node with a `state_of` edge (reads only: a graph that never
/// interned `state_of` has none). Such a node is not a problem quantity ([`crate::invoke::operands`] and the
/// state features skip it).
pub fn is_state_node(g: &Graph, n: NodeId) -> bool {
    (g.types.get("state_of")).is_some_and(|ty| !g.edges(n, ty).is_empty())
}

/// Whether `s` is a state node of `entity` (it has a `state_of` edge to it).
pub(crate) fn is_state_of(g: &Graph, t: &EffectTypes, s: NodeId, entity: NodeId) -> bool {
    // a slot version shares `state_of` with an entity's state chain until both are one form (S1-2, DB-8)
    !crate::slots::is_version(g, s) && g.edges(s, t.state_of).iter().any(|e| e.dst == entity)
}

/// What state node `s` holds.
pub fn state_of_node(g: &Graph, t: &EffectTypes, s: NodeId) -> Result<State, StateError> {
    match (g.attr(s, t.value), g.attr(s, t.unknown)) {
        (None, Some(Value::Bool(true))) => Ok(State::Unknown),
        (Some(Value::Int(v)), None) => (i64::try_from(v.clone()))
            .map(State::Value)
            .map_err(|_| StateError::Malformed("a state value beyond 64 bits")),
        _ => Err(StateError::Malformed("not a state node")),
    }
}

/// The entity's current state.
pub fn current_state(g: &Graph, t: &EffectTypes, entity: NodeId) -> Result<State, StateError> {
    match current_node(g, t, entity)? {
        None => Ok(State::Absent),
        Some(s) => state_of_node(g, t, s),
    }
}

/// Every state node of the entity, oldest first (following `version_of` back from the current one).
pub fn versions(g: &Graph, t: &EffectTypes, entity: NodeId) -> Result<Vec<NodeId>, StateError> {
    let mut out = Vec::new();
    let mut at = current_node(g, t, entity)?;
    while let Some(s) = at {
        out.push(s);
        let prev = g.edges(s, t.version_of);
        if prev.len() > 1 || out.len() > g.len() {
            return Err(StateError::Malformed(
                "a state chain that branches or cycles",
            ));
        }
        at = prev.first().map(|e| e.dst);
        if at.is_some_and(|p| !is_state_of(g, t, p, entity)) {
            return Err(StateError::Malformed(
                "a version_of edge to a node that is not a state of the entity",
            ));
        }
    }
    out.reverse();
    Ok(out)
}

/// How many versions the chain ending at `s` holds (0 for `None`): `s` and every state of `entity` it supersedes
/// through `version_of`. For an entity's current node this is its whole history.
pub(crate) fn chain_len(
    g: &Graph,
    t: &EffectTypes,
    entity: NodeId,
    s: Option<NodeId>,
) -> Result<usize, StateError> {
    let mut len = 0;
    let mut at = s;
    while let Some(s) = at {
        len += 1;
        if len > g.len() {
            return Err(StateError::Malformed("a state chain that cycles"));
        }
        at = (g.edges(s, t.version_of).into_iter())
            .map(|e| e.dst)
            .find(|&p| is_state_of(g, t, p, entity));
    }
    Ok(len)
}

/// Writes a new state node for `entity` holding `state` (Unknown or a Value), superseding `previous`.
/// The caller checks room first; used by [`observe`] and by effect application.
pub(super) fn write_state(
    g: &mut Graph,
    t: &EffectTypes,
    entity: NodeId,
    state: State,
    previous: Option<NodeId>,
    prov: Provenance,
) -> Result<NodeId, StateError> {
    let s = g.add_node(NodeKind::Quantity, prov)?;
    match state {
        State::Value(v) => g.set_attr(s, t.value, Value::Int(BigInt::from(v)))?,
        State::Unknown => g.set_attr(s, t.unknown, Value::Bool(true))?,
        State::Absent => return Err(StateError::Malformed("absent is not written")),
    }
    g.add_edge(s, t.state_of, entity, 1.0)?;
    if let Some(p) = previous {
        g.add_edge(s, t.version_of, p, 1.0)?;
    }
    Ok(s)
}

/// Records a state stated or given for `entity` (for example `Observed` from the text): a new version, never
/// an overwrite. `max_versions` bounds the entity's history; exceeding it is refused.
pub fn observe(
    g: &mut Graph,
    t: &EffectTypes,
    entity: NodeId,
    state: State,
    prov: Provenance,
    max_versions: usize,
) -> Result<NodeId, StateError> {
    if g.kind(entity) != Some(NodeKind::Entity) {
        return Err(StateError::Malformed(
            "state of a node that is not an entity",
        ));
    }
    if state == State::Absent {
        return Err(StateError::Malformed("absent is not written"));
    }
    let states = (g.incoming(entity, t.state_of).into_iter())
        .filter(|&s| !crate::slots::is_version(g, s))
        .count();
    if states >= max_versions {
        return Err(StateError::Budget("max_versions"));
    }
    let previous = current_node(g, t, entity)?;
    // Checked before writing against the current scope (the innermost open region's budgets, or the graph's),
    // so a refusal leaves nothing: the new state node takes one edge (`state_of`), two with a `version_of`.
    g.room_for(1, &[])?;
    if g.scope_budgets()?.max_edges < 1 + usize::from(previous.is_some()) {
        return Err(StateError::Budget("max_edges"));
    }
    write_state(g, t, entity, state, previous, prov)
}
