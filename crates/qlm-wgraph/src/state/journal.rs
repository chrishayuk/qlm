//! Inverse edits for an exclusive list of typed graph mutations. The
//! caller cannot hold a receipt across graphs or freely mutate the graph
//! during the list. Direct writes and reversible writes share the same
//! mutation primitives. Neither path copies a node or scans the prefix.
use super::{
    validation::Validation, Edge, Exact, Graph, NodeId, NodeKind, Provenance, StateError, TypeId,
};
use knotrail::undo::{self, Edits, Full, Reversal};
use std::{ops::Deref, sync::Arc};

/// Logical work in a typed transaction, including one which refused.
/// One change per edge, attribute, new node or newly interned name.
/// These counters are distinct from graph reads and allocator bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteWork {
    pub changes: u64,
    pub restored: u64,
    pub undo_values: u64,
    /// Largest combined undo and caller reservation during the transaction.
    pub peak_values: u64,
}

/// The only mutable access in a reversible transaction. Its shared view
/// exposes the live graph, including writes earlier in this transaction.
pub struct TypedWrite<'a>(Writer<'a>);

enum Writer<'a> {
    Direct(&'a mut Graph),
    Reversible(Edits<'a, Typed>),
}

impl Deref for TypedWrite<'_> {
    type Target = Graph;
    fn deref(&self) -> &Graph {
        match &self.0 {
            Writer::Direct(g) => g,
            Writer::Reversible(edits) => edits,
        }
    }
}

pub(super) struct Removed {
    /// Number of surviving edges before this one.
    pub slot: usize,
    pub edge: Edge,
    pub rank: usize,
}

enum Undo {
    Pop(NodeId),
    Insert(NodeId, Vec<Removed>),
    Attr {
        n: NodeId,
        t: TypeId,
        old: Option<Exact>,
        known: bool,
    },
}
struct Mark {
    nodes: usize,
    types: usize,
    revision: u64,
    entities: usize,
    proof: Option<Arc<Validation>>,
}

// Preserve the public receipt during unwinding too. Knotrail fills in the
// physical undo count before this conversion, even for a panicking callback.
struct Receipt<'a>(&'a mut WriteWork, undo::Work);
impl Drop for Receipt<'_> {
    fn drop(&mut self) {
        *self.0 = WriteWork {
            changes: self.1.changes,
            restored: self.1.restored,
            undo_values: self.1.held,
            peak_values: self.1.peak,
        };
    }
}

impl From<Full> for StateError {
    fn from(_: Full) -> Self {
        Self::Budget("typed undo values")
    }
}

impl Graph {
    /// Commit on success. A refusal restores both adjacency orders,
    /// type names, attributes, proof validity and the mutation revision.
    /// A callback panic still propagates after undo.
    /// The limit is in retained values, excluding the fixed header.
    pub fn try_typed<T, E>(
        &mut self,
        limit: u64,
        work: &mut WriteWork,
        body: impl FnOnce(TypedWrite<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut receipt = Receipt(work, undo::Work::default());
        undo::attempt::<Typed, _, _>(self, limit, &mut receipt.1, |edits| {
            body(TypedWrite(Writer::Reversible(edits)))
        })
    }
}

// The inverse of a typed change belongs to QLM. Knotrail owns reservation,
// ordering, lifetime, commit, and unwinding of the journal.
struct Typed;
impl Reversal for Typed {
    type Mark = Mark;
    type Target = Graph;
    type Undo = Undo;
    fn mark(g: &Graph) -> Mark {
        Mark {
            nodes: g.len(),
            types: g.types.len(),
            revision: g.state.revision,
            entities: g.state.entities,
            proof: g.state.validation.clone(),
        }
    }
    fn undo(g: &mut Graph, u: Undo) -> u64 {
        match u {
            Undo::Pop(src) => {
                let edge = g.nodes[src].edges.pop().expect("recorded append");
                g.nodes[edge.dst].incoming.undo_append(edge.rel, src);
            }
            Undo::Insert(src, removed) => {
                g.nodes[src]
                    .edges
                    .restore(removed.iter().map(|e| (e.slot, e.edge)));
                for e in removed.iter().rev() {
                    g.nodes[e.edge.dst]
                        .incoming
                        .restore(e.edge.rel, src, e.rank);
                }
                return removed.len() as u64;
            }
            Undo::Attr { n, t, old, known } => {
                let attrs = &mut g.nodes[n].attrs;
                let changed = match old {
                    Some(value) => attrs.insert(t, value),
                    None => attrs.shift_remove(&t),
                }
                .expect("recorded attribute");
                let index = g.state.attr_index.get_mut(&t).expect("indexed attribute");
                index.get_mut(&changed).expect("indexed value").remove(&n);
                if !known {
                    index.remove(&changed);
                }
                if let Some(v) = attrs.get(&t) {
                    index.get_mut(v).expect("old attribute").insert(n);
                }
                if index.is_empty() {
                    g.state.attr_index.remove(&t);
                }
            }
        }
        1
    }
    fn reset(g: &mut Graph, m: Mark) -> u64 {
        let restored = (g.nodes.len() - m.nodes) as u64 + (g.types.len() - m.types) as u64;
        g.nodes.truncate(m.nodes);
        g.types.truncate(m.types);
        g.state.revision = m.revision;
        g.state.entities = m.entities;
        g.state.validation = m.proof;
        restored
    }
}

impl<'a> TypedWrite<'a> {
    /// For callers already owning atomicity, e.g. initial construction.
    pub fn direct(graph: &'a mut Graph) -> Self {
        Self(Writer::Direct(graph))
    }

    /// Operations outside this contract (surfaces, regions, dense rows)
    /// cannot bypass rollback inside a reversible edit.
    pub fn direct_graph(&mut self) -> Result<&mut Graph, StateError> {
        match &mut self.0 {
            Writer::Direct(g) => Ok(g),
            Writer::Reversible(_) => {
                Err(StateError::Malformed("operation outside typed transaction"))
            }
        }
    }

    /// Values already retained alongside the caller's other scratch.
    pub fn retained(&self) -> u64 {
        match &self.0 {
            Writer::Direct(_) => 0,
            Writer::Reversible(e) => e.work().held,
        }
    }

    /// Reserve caller scratch that must survive subsequent writes. Replaces
    /// the previous caller reservation. Direct writers own their own limits.
    pub fn reserve_scratch(&mut self, held: u64) -> Result<(), StateError> {
        if let Writer::Reversible(e) = &mut self.0 {
            e.reserve(held)
                .map_err(|_| StateError::Budget("typed scratch values"))?;
        }
        Ok(())
    }

    /// Total currently held and space still available to a temporary visitor.
    pub fn scratch(&self) -> (u64, u64) {
        match &self.0 {
            Writer::Direct(_) => (0, u64::MAX),
            Writer::Reversible(e) => (e.work().held + e.reserved(), e.free()),
        }
    }

    pub fn intern(&mut self, name: &str) -> Result<TypeId, StateError> {
        match &mut self.0 {
            Writer::Direct(g) => Ok(g.types.id(name)),
            Writer::Reversible(e) => match e.types.get(name) {
                Some(t) => Ok(t),
                None => e.apply(1, 1, |g| Ok((g.types.id(name), None))),
            },
        }
    }
    pub fn add_node(&mut self, kind: NodeKind, prov: Provenance) -> Result<NodeId, StateError> {
        match &mut self.0 {
            Writer::Direct(g) => g.add_node(kind, prov),
            Writer::Reversible(e) => e.apply(1, 1, |g| Ok((g.add_node(kind, prov)?, None))),
        }
    }
    pub fn set_attr(&mut self, n: NodeId, t: TypeId, v: Exact) -> Result<(), StateError> {
        match &mut self.0 {
            Writer::Direct(g) => g.set_attr(n, t, v),
            Writer::Reversible(e) => e.apply(4, 1, |g| {
                g.editable_field(t)?;
                let known = g
                    .state
                    .attr_index
                    .get(&t)
                    .is_some_and(|m| m.contains_key(&v));
                let old = g.exchange_attr(n, t, v)?;
                Ok(((), Some(Undo::Attr { n, t, old, known })))
            }),
        }
    }
    pub fn add_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        w: f64,
    ) -> Result<(), StateError> {
        self.add_qualified_edge(src, rel, dst, w, None)
    }
    pub fn add_qualified_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        w: f64,
        q: Option<TypeId>,
    ) -> Result<(), StateError> {
        match &mut self.0 {
            Writer::Direct(g) => g.add_qualified_edge(src, rel, dst, w, q),
            Writer::Reversible(e) => e.apply(1, 1, |g| {
                g.add_qualified_edge(src, rel, dst, w, q)?;
                Ok(((), Some(Undo::Pop(src))))
            }),
        }
    }
    pub fn remove_edges(&mut self, src: NodeId, rel: TypeId) -> Result<usize, StateError> {
        match &mut self.0 {
            Writer::Direct(g) => g.remove_edges(src, rel),
            Writer::Reversible(e) => {
                e.editable_field(rel)?;
                let count = e.relation_edges(src, rel).len();
                let values = (count as u64)
                    .checked_mul(7)
                    .ok_or(StateError::Budget("typed undo values"))?;
                e.apply(values, count as u64, |g| {
                    let removed = g.erase_recording(src, rel)?;
                    debug_assert_eq!(removed.len(), count);
                    Ok((count, (count != 0).then_some(Undo::Insert(src, removed))))
                })
            }
        }
    }
}

#[cfg(test)]
mod tests;
