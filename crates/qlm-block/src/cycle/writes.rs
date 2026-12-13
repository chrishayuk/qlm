//! **Graph-write lists.** What an operator may ask to be written when a word is accepted, beside its rows on
//! the word's Token ([`super::Settlement`]): a list of [`GraphWrite`]s, applied by [`apply_writes`], the one
//! routine every such write goes through.
//!
//! A write list is **not** an effect ([`crate::effects`]): it has no content id, no roles and no state versions.
//! It ensures Entity nodes and adds or replaces edges, nothing else. A replaced edge is an overwrite: the old
//! value is gone, not superseded by a new version.
//!
//! **All or nothing.** Every write is checked against the graph's budgets in force (new nodes, and the edges
//! each source node would hold) before the first one is made; a refusal names its cause and leaves the graph as
//! it was. The list has no bound of its own: the budgets bound it.

use qlm_alu::{BigInt, Value};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind, Provenance, StateError};
use std::collections::{BTreeMap, BTreeSet};

/// The attribute an Entity node carries its word in.
pub const ENTITY_WORD: &str = "token";

/// A node a write names.
#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    /// The Token node of the word being accepted (refused where no word is being accepted).
    Token,
    /// A node already on the graph.
    Node(NodeId),
    /// The Entity node of a word: on the graph already, or ensured by an earlier write of the same list.
    Entity(u32),
}

/// One write of a list.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphWrite {
    /// Ensure the Entity node of `word` (attribute [`ENTITY_WORD`]); a new one carries `provenance`.
    Entity { word: u32, provenance: Provenance },
    /// An edge `from --relation--> to` with `weight`. `replace`: it takes the place of every `relation` edge
    /// out of `from` (an overwrite); otherwise it is added beside them.
    Edge {
        from: Place,
        relation: String,
        to: Place,
        weight: f64,
        replace: bool,
    },
}

/// Why a list was refused (nothing was written).
#[derive(Clone, Debug, PartialEq)]
pub enum WriteRefusal {
    /// A budget of the graph would be exceeded (named).
    Budget(&'static str),
    /// An edge names the Entity of a word that is not on the graph and that the list does not ensure.
    NoEntity(u32),
    /// An edge names a node that is not on the graph.
    NoNode(NodeId),
    /// An edge names the accepted word's Token where no word is being accepted.
    NoToken,
    /// An edge weight that is not finite.
    Weight,
    /// The graph refused otherwise.
    State(StateError),
}

impl std::fmt::Display for WriteRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteRefusal::Budget(b) => write!(f, "graph writes refused: budget {b}"),
            WriteRefusal::NoEntity(w) => {
                write!(f, "graph writes refused: no Entity node for word {w}")
            }
            WriteRefusal::NoNode(n) => write!(f, "graph writes refused: no node {n}"),
            WriteRefusal::NoToken => write!(f, "graph writes refused: no word is being accepted"),
            WriteRefusal::Weight => write!(f, "graph writes refused: a weight that is not finite"),
            WriteRefusal::State(e) => write!(f, "graph writes refused: {e:?}"),
        }
    }
}

fn state(e: StateError) -> WriteRefusal {
    match e {
        StateError::Budget(b) => WriteRefusal::Budget(b),
        StateError::NoNode(n) => WriteRefusal::NoNode(n),
        StateError::Weight => WriteRefusal::Weight,
        e => WriteRefusal::State(e),
    }
}

/// What a list wrote, in order: the Entity nodes it added (word, node) and its edges (from, relation, to,
/// weight, whether it replaced). Kept by the caller for traces and replay.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppliedWrites {
    pub entities: Vec<(u32, NodeId)>,
    pub edges: Vec<(NodeId, String, NodeId, f64, bool)>,
}

impl AppliedWrites {
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty() && self.edges.is_empty()
    }
}

/// The Entity node of `word` on `g`, if there is one.
pub fn entity(g: &Graph, word: u32) -> Option<NodeId> {
    let t = g.types.get(ENTITY_WORD)?;
    (g.with_attr(t, &Value::Int(BigInt::from(word))).first()).copied()
}

/// A source of edges while a list is checked: a node on the graph, or an Entity the list will add.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Old(NodeId),
    New(u32),
}

/// Applies `writes` to `g` in order, with `token` the accepted word's Token node, if a word is being accepted
/// (see the module docs).
pub fn apply_writes(
    g: &mut Graph,
    token: Option<NodeId>,
    writes: &[GraphWrite],
) -> Result<AppliedWrites, WriteRefusal> {
    if writes.is_empty() {
        return Ok(AppliedWrites::default());
    }
    // check: the nodes to add, and per source the edges it would newly hold
    let max_edges = g.scope_budgets().map_err(state)?.max_edges;
    let mut new: BTreeSet<u32> = BTreeSet::new();
    let mut added: BTreeMap<Source, usize> = BTreeMap::new();
    let mut replaced: BTreeMap<Source, BTreeSet<&str>> = BTreeMap::new();
    let place = |g: &Graph, new: &BTreeSet<u32>, p: &Place| match *p {
        Place::Token => token.map(Source::Old).ok_or(WriteRefusal::NoToken),
        Place::Node(n) if g.kind(n).is_some() => Ok(Source::Old(n)),
        Place::Node(n) => Err(WriteRefusal::NoNode(n)),
        Place::Entity(w) => match entity(g, w) {
            Some(n) => Ok(Source::Old(n)),
            None if new.contains(&w) => Ok(Source::New(w)),
            None => Err(WriteRefusal::NoEntity(w)),
        },
    };
    for w in writes {
        match w {
            GraphWrite::Entity { word, .. } => {
                if entity(g, *word).is_none() {
                    new.insert(*word);
                }
            }
            GraphWrite::Edge {
                from,
                relation,
                to,
                weight,
                replace,
            } => {
                if !weight.is_finite() {
                    return Err(WriteRefusal::Weight);
                }
                let src = place(g, &new, from)?;
                place(g, &new, to)?;
                match replace {
                    true => {
                        replaced.entry(src).or_default().insert(relation);
                    }
                    false => *added.entry(src).or_default() += 1,
                }
            }
        }
    }
    let mut room: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut sources: BTreeSet<Source> = added.keys().copied().collect();
    sources.extend(replaced.keys().copied());
    for src in sources {
        let adds = added.get(&src).copied().unwrap_or(0);
        let relations = replaced.get(&src);
        match src {
            Source::Old(n) => {
                // a relation the node already holds is overwritten and takes no room
                let held = |r: &&str| {
                    (g.types.get(r)).is_some_and(|t| g.out_edges(n).iter().any(|e| e.rel == t))
                };
                let fresh = relations.map_or(0, |rs| rs.iter().filter(|r| !held(r)).count());
                room.insert(n, adds + fresh);
            }
            Source::New(_) => {
                if adds + relations.map_or(0, |rs| rs.len()) > max_edges {
                    return Err(WriteRefusal::Budget("max_edges"));
                }
            }
        }
    }
    let edges: Vec<(NodeId, usize)> = room.into_iter().collect();
    g.room_for(new.len(), &edges).map_err(state)?;
    // write
    let mut out = AppliedWrites::default();
    let node = |g: &Graph, p: &Place| match *p {
        Place::Token => token.expect("checked"),
        Place::Node(n) => n,
        Place::Entity(w) => entity(g, w).expect("checked: on the graph or ensured before"),
    };
    for w in writes {
        match w {
            GraphWrite::Entity { word, provenance } => {
                if entity(g, *word).is_none() {
                    let t = g.types.id(ENTITY_WORD);
                    let n = (g.add_node(NodeKind::Entity, provenance.clone())).map_err(state)?;
                    (g.set_attr(n, t, Value::Int(BigInt::from(*word)))).map_err(state)?;
                    out.entities.push((*word, n));
                }
            }
            GraphWrite::Edge {
                from,
                relation,
                to,
                weight,
                replace,
            } => {
                let (src, dst) = (node(g, from), node(g, to));
                let r = g.types.id(relation);
                match replace {
                    true => g.set_edge(src, r, dst, *weight),
                    false => g.add_edge(src, r, dst, *weight),
                }
                .map_err(state)?;
                out.edges
                    .push((src, relation.clone(), dst, *weight, *replace));
            }
        }
    }
    Ok(out)
}
