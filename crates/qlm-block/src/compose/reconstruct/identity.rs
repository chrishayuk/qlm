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
    /// An Entity of the slot memory: its word (as written) and its rank among the Entities carrying that word, in
    /// creation order from 1, which replay reproduces. Namesakes (C3) are distinct keys, never paired by word alone.
    Entity {
        word: String,
        ordinal: usize,
    },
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
            LogicalKey::Entity { word, ordinal } => write!(f, "Entity {word} #{ordinal}"),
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
    /// Keys more than one node has (two mentions at one offset): such a key names no
    /// node ([`KeyMap::node`]) and is ambiguous ([`KeyMap::is_ambiguous`]), never paired by position.
    duplicates: std::collections::HashSet<LogicalKey>,
}

impl KeyMap {
    /// The keys of graph `g`'s nodes, made by the committed transitions `log` (each with the node ids it created).
    pub fn of(g: &Graph, log: &[Committed]) -> KeyMap {
        let mut anchor_of = vec![CONSTRUCTION; g.len()];
        for c in log {
            for n in c.nodes.clone().filter(|&n| n < g.len()) {
                anchor_of[n] = c.tokens_before;
            }
        }
        let mut map = KeyMap::default();
        // each word's Entities so far, in creation (node) order
        let mut namesakes: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for n in 0..g.len() {
            let kind = g.kind(n).unwrap_or_default();
            let key = Self::semantic(g, n, kind, |word| {
                let ordinal = namesakes.entry(word.to_owned()).or_insert(0);
                *ordinal += 1;
                *ordinal
            });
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
            if map.nodes.insert(key.clone(), n).is_some() {
                map.duplicates.insert(key.clone());
            }
            map.keys.push(key);
        }
        map
    }

    fn semantic(
        g: &Graph,
        n: NodeId,
        kind: NodeKind,
        ordinal: impl FnOnce(&str) -> usize,
    ) -> Option<LogicalKey> {
        let index = |n| g.token_nodes().binary_search(&n).ok();
        match kind {
            NodeKind::Token => index(n).map(LogicalKey::Token),
            NodeKind::Capability => g.model_ref(n).map(LogicalKey::Capability),
            NodeKind::Entity => {
                let word = g.attr(n, g.types.get(ENTITY_WORD)?)?.to_string();
                Some(LogicalKey::Entity {
                    ordinal: ordinal(&word),
                    word,
                })
            }
            NodeKind::Quantity => {
                let offset = g.attr(n, g.types.get(MENTION_OFFSET)?)?.to_string();
                let token = g
                    .incoming_sources(n, g.types.get(MENTIONS)?)
                    .find_map(index)?;
                Some(LogicalKey::Mention { token, offset })
            }
            _ => None,
        }
    }

    /// Resolve just the endpoints of an intervention on the graph before
    /// mutation. Only anchored nodes require the transition history. Cold
    /// reconstruction still builds both complete maps to check ambiguity.
    pub(in crate::compose) fn projection<'a>(
        g: &'a Graph,
        log: &'a [Committed],
    ) -> impl FnMut(NodeId) -> Option<LogicalKey> + 'a {
        let mut full = None;
        move |n| {
            let kind = g.kind(n)?;
            Self::semantic(g, n, kind, |_| {
                // Exact attributes use canonical, type-distinct text. Preserve
                // the ordinal among earlier same-word Entities only.
                let t = g.types.get(ENTITY_WORD).expect("semantic Entity");
                let word = g.attr(n, t).expect("semantic Entity");
                1 + g
                    .matching_nodes(t, word)
                    .take_while(|&other| other < n)
                    .filter(|&other| g.kind(other) == Some(NodeKind::Entity))
                    .count()
            })
            .or_else(|| full.get_or_insert_with(|| Self::of(g, log)).key(n).cloned())
        }
    }

    /// Node `n`'s key.
    pub fn key(&self, n: NodeId) -> Option<&LogicalKey> {
        self.keys.get(n)
    }

    /// The node of key `k` (`None`: no node has it, or more than one has: [`KeyMap::is_ambiguous`]).
    pub fn node(&self, k: &LogicalKey) -> Option<NodeId> {
        match self.duplicates.contains(k) {
            true => None,
            false => self.nodes.get(k).copied(),
        }
    }

    /// Whether more than one node has key `k`.
    pub fn is_ambiguous(&self, k: &LogicalKey) -> bool {
        self.duplicates.contains(k)
    }

    /// Whether key `k` names the same entity in this map and in `other`: a key that is not anchored always does; an
    /// anchored key only when both made the same number of nodes of its kind at its anchor.
    pub fn same_anchor(&self, other: &KeyMap, k: &LogicalKey) -> bool {
        if self.is_ambiguous(k) || other.is_ambiguous(k) {
            return false;
        }
        match k {
            LogicalKey::Anchored { anchor, kind, .. } => {
                let made = |m: &KeyMap| m.made.get(&(*anchor, *kind)).copied().unwrap_or(0);
                made(self) == made(other)
            }
            _ => true,
        }
    }
}

/// A reconstruction epoch: the number of reconstructions a session had adopted when a node id was taken. Node ids
/// are read in the epoch they were taken in: an id of the current epoch names the node it names now; an id of an
/// earlier one is carried forward through each reconstruction since ([`Epochs::resolve`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Epoch(pub u32);

impl std::fmt::Display for Epoch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "epoch {}", self.0)
    }
}

/// A node id with the reconstruction epoch it was taken in: what the engine hands a caller to name a node by, so the
/// id is never read in another epoch than its own ([`Epochs::resolve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StampedNode {
    pub node: NodeId,
    pub epoch: Epoch,
}

/// Why a node id of an earlier epoch does not resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpochError {
    /// The node it named then is derived (rebuilt, not carried), or is no longer on the graph.
    Stale { node: NodeId },
    /// No such epoch yet.
    Unknown { epoch: Epoch },
}

/// How node ids carry across a session's reconstructions: for each one adopted, where every node of the graph before
/// it is after it (an authoritative node: the node of its logical key; a derived node: none).
#[derive(Clone, Debug, Default)]
pub struct Epochs {
    /// `maps[e][id]`: the id in epoch e + 1 of node `id` of epoch e (`None`: not carried).
    maps: Vec<Vec<Option<NodeId>>>,
}

impl Epochs {
    /// The current epoch: the number of reconstructions adopted.
    pub fn current(&self) -> Epoch {
        Epoch(self.maps.len() as u32)
    }

    /// These epochs and one more: the reconstruction from `live` (keys `lk`) to the graph of keys `sk`.
    pub(crate) fn advanced(&self, live: &Graph, lk: &KeyMap, sk: &KeyMap) -> Epochs {
        let map = (0..live.len())
            .map(|n| match super::authority::node_is_authoritative(live, n) {
                true => lk.key(n).and_then(|k| sk.node(k)),
                false => None,
            })
            .collect();
        let mut maps = self.maps.clone();
        maps.push(map);
        Epochs { maps }
    }

    /// The node now of id `id` taken in `epoch`: itself in the current epoch; carried through every reconstruction
    /// since, otherwise.
    pub fn resolve(&self, id: NodeId, epoch: Epoch) -> Result<NodeId, EpochError> {
        let from = epoch.0 as usize;
        if from > self.maps.len() {
            return Err(EpochError::Unknown { epoch });
        }
        self.maps[from..].iter().try_fold(id, |n, map| {
            map.get(n)
                .copied()
                .flatten()
                .ok_or(EpochError::Stale { node: id })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_wgraph::{Mode, Predict, Provenance, StateBudgets};

    #[test]
    fn requested_keys_match_full_map_including_namesakes_and_anchors() {
        let mut g = with_entities(&["5", "7", "5", "5"]);
        let by = Provenance {
            mode: Mode::Observed,
            by: None,
            op: String::new(),
        };
        g.add_node(NodeKind::Result, by.clone()).unwrap();
        g.add_node(NodeKind::Result, by).unwrap();
        let all = KeyMap::of(&g, &[]);
        let mut requested = KeyMap::projection(&g, &[]);
        for n in (0..=g.len()).rev() {
            assert_eq!(requested(n).as_ref(), all.key(n));
        }
    }

    /// "0 1" and an Entity of word `w` per item of `words`.
    fn with_entities(words: &[&str]) -> Graph {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 16,
            max_edges: 4,
            max_dense_values: 0,
        });
        for tok in [0, 1] {
            g.add(tok);
        }
        let t = g.types.id(ENTITY_WORD);
        for w in words {
            let prov = Provenance {
                mode: Mode::Observed,
                by: None,
                op: String::new(),
            };
            let n = g.add_node(NodeKind::Entity, prov).unwrap();
            g.set_attr(n, t, w.parse().unwrap()).unwrap();
        }
        g
    }

    fn entity(word: &str, ordinal: usize) -> LogicalKey {
        LogicalKey::Entity {
            word: word.into(),
            ordinal,
        }
    }

    #[test]
    fn namesakes_have_distinct_keys_by_their_rank_among_the_word_s_entities() {
        let g = with_entities(&["5", "5", "7"]);
        let keys = KeyMap::of(&g, &[]);
        let (five, again, seven) = (entity("5", 1), entity("5", 2), entity("7", 1));
        for k in [&five, &again, &seven] {
            assert!(!keys.is_ambiguous(k), "{k}");
        }
        assert_eq!(keys.node(&five), Some(2));
        assert_eq!(
            keys.node(&again),
            Some(3),
            "the second Entity of a word is named"
        );
        assert_eq!(keys.node(&seven), Some(4));
        assert_eq!(again.to_string(), "Entity 5 #2");
        // a graph with one Entity of the word has no second one to name
        assert_eq!(
            KeyMap::of(&with_entities(&["5", "7"]), &[]).node(&again),
            None
        );
        assert_eq!(keys.node(&LogicalKey::Token(1)), Some(1));
    }

    fn epochs(maps: Vec<Vec<Option<NodeId>>>) -> Epochs {
        Epochs { maps }
    }

    #[test]
    fn an_id_of_the_current_epoch_is_itself() {
        let e = epochs(vec![vec![None, Some(0)]]);
        assert_eq!(e.current(), Epoch(1));
        assert_eq!(e.resolve(0, Epoch(1)), Ok(0));
        assert_eq!(e.resolve(7, Epoch(1)), Ok(7));
    }

    #[test]
    fn an_earlier_id_is_carried_through_every_reconstruction_since() {
        // epoch 0 -> 1: node 1 moved to 0, node 0 derived; epoch 1 -> 2: node 0 moved to 2
        let e = epochs(vec![vec![None, Some(0)], vec![Some(2), None, None]]);
        assert_eq!(e.resolve(1, Epoch(0)), Ok(2));
        assert_eq!(e.resolve(0, Epoch(1)), Ok(2));
        // the same id taken in different epochs names different nodes
        assert_eq!(e.resolve(1, Epoch(1)), Err(EpochError::Stale { node: 1 }));
    }

    #[test]
    fn a_derived_or_unknown_id_is_refused() {
        let e = epochs(vec![vec![None, Some(0)]]);
        assert_eq!(e.resolve(0, Epoch(0)), Err(EpochError::Stale { node: 0 }));
        assert_eq!(e.resolve(5, Epoch(0)), Err(EpochError::Stale { node: 5 }));
        assert_eq!(
            e.resolve(0, Epoch(2)),
            Err(EpochError::Unknown { epoch: Epoch(2) })
        );
    }
}
