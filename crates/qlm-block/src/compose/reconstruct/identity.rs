//! Logical identity: a key for every node that names the same entity wherever reconstruction places it, anchored to
//! its authoritative source, never to a position in the whole document.
//!
//! - a Token: its index among the Token nodes;
//! - a Capability: its model-graph object;
//! - an Entity of the slot memory: its word;
//! - a quantity mention: its Token's index and its offset there;
//! - any other node: the Token index current when the transition that created it ran (its anchor), its kind, and
//!   its ordinal among the nodes of that kind created at that anchor. Nodes made at construction are anchored at
//!   [`CONSTRUCTION`].
//!
//! An anchored key pairs nodes by order within one Token's creations only, and only when the two sessions created
//! the same number of nodes of that kind there ([`KeyMap::same_anchor`]); where they did not, a key through that
//! anchor is ambiguous and is refused, never paired by position.

use super::Committed;
use crate::compose::numeric_step::{MENTIONS, MENTION_OFFSET};
use crate::cycle::ENTITY_WORD;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, ModelRef, NodeKind};
use std::collections::HashMap;

/// The anchor of nodes made before any transition (at construction).
pub const CONSTRUCTION: usize = usize::MAX;

/// A node's logical identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LogicalKey {
    Token(usize),
    Capability(ModelRef),
    /// An Entity of the slot memory, by its word (as written).
    Entity(String),
    /// A quantity mention: its Token's index and its offset there (as written).
    Mention {
        token: usize,
        offset: String,
    },
    Anchored {
        anchor: usize,
        kind: NodeKind,
        ordinal: usize,
    },
}

impl std::fmt::Display for LogicalKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LogicalKey::Token(i) => write!(f, "Token {i}"),
            LogicalKey::Capability(m) => write!(f, "Capability {:02x?}", &m.0[..4]),
            LogicalKey::Entity(w) => write!(f, "Entity {w}"),
            LogicalKey::Mention { token, offset } => write!(f, "mention {offset} of Token {token}"),
            LogicalKey::Anchored {
                anchor,
                kind,
                ordinal,
            } => match *anchor {
                CONSTRUCTION => write!(f, "{kind:?} {ordinal} of the construction"),
                a => write!(f, "{kind:?} {ordinal} at Token {a}"),
            },
        }
    }
}

/// Every node's key on one graph, and the node of every key.
#[derive(Clone, Debug, Default)]
pub struct KeyMap {
    keys: Vec<LogicalKey>,
    nodes: HashMap<LogicalKey, NodeId>,
    /// Anchored nodes made, by (anchor, kind).
    made: HashMap<(usize, NodeKind), usize>,
}

impl KeyMap {
    /// The keys of graph `g`'s nodes, made by the committed transitions `log` (each with the node ids it created).
    pub fn of(g: &Graph, log: &[Committed]) -> KeyMap {
        let tokens = g.token_nodes();
        let token_index = |n: NodeId| tokens.binary_search(&n).ok();
        let (mentions, offset, word) = (
            g.types.get(MENTIONS),
            g.types.get(MENTION_OFFSET),
            g.types.get(ENTITY_WORD),
        );
        let mut anchor_of = vec![CONSTRUCTION; g.len()];
        for c in log {
            for n in c.nodes.clone().filter(|&n| n < g.len()) {
                anchor_of[n] = c.tokens_before;
            }
        }
        let mut map = KeyMap::default();
        for n in 0..g.len() {
            let kind = g.kind(n).unwrap_or_default();
            let mention = || {
                let off = g.attr(n, offset?)?.to_string();
                let from = g.incoming(n, mentions?).into_iter().find_map(token_index)?;
                Some(LogicalKey::Mention {
                    token: from,
                    offset: off,
                })
            };
            let key = match kind {
                NodeKind::Token => token_index(n).map(LogicalKey::Token),
                NodeKind::Capability => g.model_ref(n).map(LogicalKey::Capability),
                NodeKind::Entity => {
                    (word.and_then(|t| g.attr(n, t))).map(|w| LogicalKey::Entity(w.to_string()))
                }
                NodeKind::Quantity => mention(),
                _ => None,
            };
            let key = key.unwrap_or_else(|| {
                let anchor = anchor_of[n];
                let made = map.made.entry((anchor, kind)).or_default();
                *made += 1;
                LogicalKey::Anchored {
                    anchor,
                    kind,
                    ordinal: *made - 1,
                }
            });
            map.nodes.insert(key.clone(), n);
            map.keys.push(key);
        }
        map
    }

    /// Node `n`'s key.
    pub fn key(&self, n: NodeId) -> Option<&LogicalKey> {
        self.keys.get(n)
    }

    /// The node of key `k` (`None`: no node has it).
    pub fn node(&self, k: &LogicalKey) -> Option<NodeId> {
        self.nodes.get(k).copied()
    }

    /// Whether key `k` names the same entity in this map and in `other`: a key that is not anchored always does; an
    /// anchored key only when both made the same number of nodes of its kind at its anchor.
    pub fn same_anchor(&self, other: &KeyMap, k: &LogicalKey) -> bool {
        match k {
            LogicalKey::Anchored { anchor, kind, .. } => {
                let made = |m: &KeyMap| m.made.get(&(*anchor, *kind)).copied().unwrap_or(0);
                made(self) == made(other)
            }
            _ => true,
        }
    }
}

/// Node ids callers may hold from before a reconstruction, by the logical key they named then: an authoritative node
/// that moved resolves to where its key is now; a derived node's id from before is stale. Composed across successive
/// reconstructions (an id from any earlier one resolves the same way). Ids the graph gives after the reconstruction
/// are read as they are; an id that both names a moved or derived node from before and a different node of the kind
/// the request needs now cannot be read either way, so it is refused ([`HeldIds::resolve`]).
#[derive(Clone, Debug, Default)]
pub struct HeldIds {
    /// id from before -> (the node it names now, `None`: derived, not carried; the key it named)
    held: HashMap<NodeId, (Option<NodeId>, LogicalKey)>,
}

impl HeldIds {
    /// These ids, carried across a reconstruction from `live` (keys `lk`) to `side` (keys `sk`).
    pub(crate) fn across(&self, live: &Graph, lk: &KeyMap, sk: &KeyMap) -> HeldIds {
        let mut held = HashMap::new();
        let carry = |k: &LogicalKey, authoritative: bool| match authoritative {
            true => sk.node(k),
            false => None,
        };
        for (&old, (now, key)) in &self.held {
            let next = now.and_then(|_| carry(key, true));
            held.insert(old, (next, key.clone()));
        }
        for n in 0..live.len() {
            let Some(k) = lk.key(n) else { continue };
            let authoritative = super::authority::node_is_authoritative(live, n);
            let now = carry(k, authoritative);
            if now != Some(n) {
                held.entry(n).or_insert((now, k.clone()));
            }
        }
        HeldIds { held }
    }

    /// The node a request's id `id` names on graph `g` (keys `keys`); `is_target`: whether a node is of the kind the
    /// request needs. Refused (`Err(id)`) when it names a derived node from before, or could name either of two.
    pub(crate) fn resolve(
        &self,
        id: NodeId,
        g: &Graph,
        keys: &KeyMap,
        is_target: &dyn Fn(&Graph, NodeId) -> bool,
    ) -> Result<NodeId, NodeId> {
        let Some((now, key)) = self.held.get(&id) else {
            return Ok(id);
        };
        if keys.key(id) == Some(key) {
            return Ok(id);
        }
        let current = id < g.len() && is_target(g, id);
        match (now, current) {
            (Some(n), false) => Ok(*n),
            _ => Err(id),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }
}
