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
    Mention { token: usize, offset: String },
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
                NodeKind::Entity => (word.and_then(|t| g.attr(n, t))).map(|w| LogicalKey::Entity(w.to_string())),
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
