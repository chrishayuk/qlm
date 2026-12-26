//! The first difference between two working graphs' state, bit for bit, with the types a caller declares derived
//! left out ([`Graph::first_difference`]). Types are compared by name, not by id: two graphs built the same way may
//! intern a name at different ids.
//!
//! Compared, per node in id order: its kind, provenance, model-graph object, surface and successor token; its sparse features
//! and their discarded mass; its exact attributes; its edges in order (relation by name, target id, weight); its dense
//! rows. And for the graph: the number of nodes, the Token nodes in order, the sentence and position counters.
//! Floating-point values are compared by their bits (so -0.0 differs from 0.0, and a NaN equals itself).
//! Not compared: budgets, the trace, addressing counters (configuration and accounting, not state).

use crate::basics::{NodeId, TypeId};
use crate::Graph;

/// Where two graphs first differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphDifference {
    /// The node counts, the Token node lists, or the sentence or position counters differ.
    Structure(&'static str),
    /// Node `node` differs in what it is: kind, provenance, model-graph object, surface or successor token.
    Node { node: NodeId, what: &'static str },
    /// Node `node` differs in its state of type `name` (a sparse feature, an attribute, a relation or a dense row).
    State {
        node: NodeId,
        part: StatePart,
        name: String,
    },
}

/// Which part of a node's state a [`GraphDifference::State`] is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatePart {
    Feature,
    Attribute,
    Relation,
    Dense,
}

impl StatePart {
    pub fn name(self) -> &'static str {
        match self {
            StatePart::Feature => "feature",
            StatePart::Attribute => "attribute",
            StatePart::Relation => "relation",
            StatePart::Dense => "dense",
        }
    }
}

impl std::fmt::Display for GraphDifference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphDifference::Structure(w) => write!(f, "the graphs differ in their {w}"),
            GraphDifference::Node { node, what } => write!(f, "node {node} differs in its {what}"),
            GraphDifference::State { node, part, name } => {
                write!(f, "node {node} differs in its {} {name}", part.name())
            }
        }
    }
}

fn bits(x: f64) -> u64 {
    x.to_bits()
}

impl Graph {
    /// The first difference between this graph's state and `other`'s, leaving out every type whose name
    /// `derived(name)` declares derived; `None`: equal, bit for bit.
    pub fn first_difference(
        &self,
        other: &Graph,
        derived: &dyn Fn(&str) -> bool,
    ) -> Option<GraphDifference> {
        use GraphDifference as D;
        if self.nodes.len() != other.nodes.len() {
            return Some(D::Structure("node counts"));
        }
        if self.token_nodes != other.token_nodes {
            return Some(D::Structure("Token nodes"));
        }
        if (self.sent, self.pos, self.current) != (other.sent, other.pos, other.current) {
            return Some(D::Structure("sentence and position counters"));
        }
        for (i, (a, b)) in self.nodes.iter().zip(&other.nodes).enumerate() {
            let n = i as NodeId;
            let node = |what| Some(D::Node { node: n, what });
            if a.kind != b.kind {
                return node("kind");
            }
            if a.prov != b.prov {
                return node("provenance");
            }
            if a.model != b.model {
                return node("model-graph object");
            }
            if a.surface != b.surface {
                return node("surface");
            }
            if a.succ != b.succ {
                return node("successor token");
            }
            let state = |part, name: &str| {
                Some(D::State {
                    node: n,
                    part,
                    name: name.to_string(),
                })
            };
            // sparse features and their discarded mass, by name
            let feats = |g: &Graph, x: &crate::node::Node| {
                let mut v: Vec<(String, (Vec<(crate::basics::Value, u64)>, u64))> =
                    (0..x.feats.len())
                        .filter(|&t| !x.feats[t].is_empty() || x.disc(t as TypeId) != 0.0)
                        .map(|t| {
                            let f = x.feats[t].iter().map(|(k, w)| (*k, bits(*w))).collect();
                            let name = g.types.name(t as TypeId).to_string();
                            (name, (f, bits(x.disc(t as TypeId))))
                        })
                        .filter(|f| !derived(&f.0))
                        .collect();
                v.sort_by(|p, q| p.0.cmp(&q.0));
                v
            };
            if let Some(name) = first_named(&feats(self, a), &feats(other, b)) {
                return state(StatePart::Feature, &name);
            }
            // exact attributes, by name
            let attrs = |g: &Graph, x: &crate::node::Node| {
                let mut v: Vec<(String, qlm_alu::Value)> = (x.attrs.iter())
                    .map(|(t, val)| (g.types.name(*t).to_string(), val.clone()))
                    .filter(|p| !derived(&p.0))
                    .collect();
                v.sort_by(|p, q| p.0.cmp(&q.0));
                v
            };
            if let Some(name) = first_named(&attrs(self, a), &attrs(other, b)) {
                return state(StatePart::Attribute, &name);
            }
            // edges in order: relation by name, target, weight
            let edges = |g: &Graph, x: &crate::node::Node| {
                (x.edges.as_slice().iter())
                    .map(|e| {
                        let qualifier = e.qualifier.map(|q| g.types.name(q).to_string());
                        (
                            g.types.name(e.rel).to_string(),
                            (e.dst, bits(e.weight), qualifier),
                        )
                    })
                    .filter(|e| !derived(&e.0))
                    .collect::<Vec<_>>()
            };
            if let Some(name) = first_named(&edges(self, a), &edges(other, b)) {
                return state(StatePart::Relation, &name);
            }
        }
        // dense rows, by type name, per node
        let dense = |g: &Graph| {
            let mut v: Vec<(String, NodeId, Vec<u64>)> = (g.state.dense.rows_by_type())
                .filter(|(t, _, _)| !derived(g.types.name(*t)))
                .map(|(t, n, row)| {
                    (
                        g.types.name(t).to_string(),
                        n,
                        row.iter().map(|x| bits(*x)).collect(),
                    )
                })
                .collect();
            v.sort_by(|p, q| (p.1, &p.0).cmp(&(q.1, &q.0)));
            v
        };
        let (da, db) = (dense(self), dense(other));
        if da != db {
            let (n, name) = (da.iter().zip(&db))
                .find(|(p, q)| p != q)
                .map(|(p, _)| (p.1, p.0.clone()))
                .unwrap_or_else(|| {
                    let longer = if da.len() > db.len() { &da } else { &db };
                    let x = &longer[da.len().min(db.len())];
                    (x.1, x.0.clone())
                });
            return Some(D::State {
                node: n,
                part: StatePart::Dense,
                name,
            });
        }
        None
    }
}

/// The name of the first entry where two lists of named values differ (one list's extra entry, when one is a prefix
/// of the other); `None`: equal.
fn first_named<X: PartialEq>(a: &[(String, X)], b: &[(String, X)]) -> Option<String> {
    if let Some((p, _)) = a.iter().zip(b).find(|(p, q)| p != q) {
        return Some(p.0.clone());
    }
    let longer = if a.len() > b.len() { a } else { b };
    longer.get(a.len().min(b.len())).map(|p| p.0.clone())
}
