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

enum Undo {
    Edges(knotrail::linked::Change<Edge>),
    Attr(knotrail::attributes::Change<TypeId, Exact>),
}
struct Mark {
    nodes: usize,
    types: usize,
    revision: u64,
    proof: Option<Arc<Validation>>,
    line: crate::state::sequence::line::Line,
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
            proof: g.state.validation.clone(),
            line: g.state.line,
        }
    }
    fn undo(g: &mut Graph, u: Undo) -> u64 {
        match u {
            Undo::Edges(change) => return g.state.links.undo(change) as u64,
            Undo::Attr(change) => g.state.attrs.undo(change),
        }
        1
    }
    fn reset(g: &mut Graph, m: Mark) -> u64 {
        let restored = (g.nodes.len() - m.nodes) as u64 + (g.types.len() - m.types) as u64;
        (m.nodes..g.nodes.len()).for_each(|n| g.unindex_node(n));
        g.nodes.truncate(m.nodes);
        g.state.links.truncate(m.nodes);
        g.state.attrs.truncate(m.nodes);
        g.types.truncate(m.types);
        g.state.revision = m.revision;
        g.state.validation = m.proof;
        g.state.line = m.line;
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
        let id = |g: &mut Graph| g.types.try_id(name).ok_or(StateError::Budget("type names"));
        match &mut self.0 {
            Writer::Direct(g) => id(g),
            Writer::Reversible(e) => match e.types.get(name) {
                Some(t) => Ok(t),
                None => e.apply(1, 1, |g| Ok((id(g)?, None))),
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
                let change = g.exchange_attr(n, t, v)?;
                Ok(((), Some(Undo::Attr(change))))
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
                g.editable_field(rel)?;
                let change = g.append_edge(src, rel, dst, w, q)?;
                Ok(((), Some(Undo::Edges(change))))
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
                    Ok((count, removed.map(Undo::Edges)))
                })
            }
        }
    }
}

#[cfg(test)]
mod tests;
