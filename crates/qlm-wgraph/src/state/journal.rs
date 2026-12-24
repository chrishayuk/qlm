//! Inverse edits for an exclusive list of typed graph mutations. The
//! caller cannot hold a receipt across graphs or freely mutate the graph
//! during the list. Direct writes and reversible writes share the same
//! mutation primitives. Neither path copies a node or scans the prefix.
use super::{
    validation::Validation, Edge, Exact, Graph, NodeId, NodeKind, Provenance, StateError, TypeId,
};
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
pub struct TypedWrite<'a> {
    graph: &'a mut Graph,
    journal: Option<&'a mut Journal>,
}

impl Deref for TypedWrite<'_> {
    type Target = Graph;
    fn deref(&self) -> &Graph {
        self.graph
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
struct Journal {
    nodes: usize,
    types: usize,
    revision: u64,
    entities: usize,
    proof: Option<Arc<Validation>>,
    undo: Vec<Undo>,
    limit: u64,
    other: u64,
    work: WriteWork,
}

// Kept outside the writer passed to the callback. A callback that
// unwinds or drops its writer early cannot commit a partial transaction.
struct Transaction<'a> {
    graph: &'a mut Graph,
    journal: Journal,
    work: &'a mut WriteWork,
    committed: bool,
}

impl Drop for Transaction<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.journal.restore(self.graph);
        }
        *self.work = self.journal.work;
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
        let journal = Journal {
            nodes: self.len(),
            types: self.types.len(),
            revision: self.state.revision,
            entities: self.state.entities,
            proof: self.state.validation.clone(),
            undo: vec![],
            limit,
            other: 0,
            work: WriteWork::default(),
        };
        let mut tx = Transaction {
            graph: self,
            journal,
            work,
            committed: false,
        };
        let result = body(TypedWrite {
            graph: tx.graph,
            journal: Some(&mut tx.journal),
        });
        tx.committed = result.is_ok();
        result
    }
}

impl Journal {
    fn room(&self, values: u64) -> Result<(), StateError> {
        if values > self.limit - self.work.undo_values - self.other {
            return Err(StateError::Budget("typed undo values"));
        }
        Ok(())
    }
    fn record(&mut self, values: u64, undo: Option<Undo>) {
        self.work.undo_values += values;
        self.work.changes += 1;
        self.work.peak_values = self
            .work
            .peak_values
            .max(self.other + self.work.undo_values);
        if let Some(u) = undo {
            self.undo.push(u);
        }
    }
    fn restore(&mut self, g: &mut Graph) {
        for u in self.undo.drain(..).rev() {
            match u {
                Undo::Pop(src) => {
                    let node = &mut g.nodes[src];
                    let edge = node.edges.pop().expect("recorded append");
                    let end = node.outgoing.partition_point(|&(t, _)| t <= edge.rel);
                    assert_eq!(node.outgoing.remove(end - 1), (edge.rel, node.edges.len()));
                    g.nodes[edge.dst].incoming.undo_append(edge.rel, src);
                }
                Undo::Insert(src, removed) => {
                    // Restore the whole outgoing list in place. Each survivor
                    // moves once, even when the removed edges interleaved.
                    let node = &mut g.nodes[src];
                    let mut end = node.edges.len();
                    node.edges.resize(end + removed.len(), removed[0].edge);
                    for (i, e) in removed.iter().enumerate().rev() {
                        let dst = e.slot + i;
                        node.edges.copy_within(e.slot..end, dst + 1);
                        node.edges[dst] = e.edge;
                        end = e.slot;
                    }
                    node.index_outgoing();
                    for e in removed.iter().rev() {
                        g.nodes[e.edge.dst]
                            .incoming
                            .restore(e.edge.rel, src, e.rank);
                    }
                    self.work.restored += removed.len() as u64 - 1;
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
            self.work.restored += 1;
        }
        self.work.restored +=
            (g.nodes.len() - self.nodes) as u64 + (g.types.len() - self.types) as u64;
        g.nodes.truncate(self.nodes);
        g.types.truncate(self.types);
        g.state.revision = self.revision;
        g.state.entities = self.entities;
        g.state.validation = self.proof.take();
    }
}

impl<'a> TypedWrite<'a> {
    /// For callers already owning atomicity, e.g. initial construction.
    pub fn direct(graph: &'a mut Graph) -> Self {
        Self {
            graph,
            journal: None,
        }
    }

    /// Operations outside this contract (surfaces, regions, dense rows)
    /// cannot bypass rollback inside a reversible edit.
    pub fn direct_graph(&mut self) -> Result<&mut Graph, StateError> {
        if self.journal.is_some() {
            return Err(StateError::Malformed("operation outside typed transaction"));
        }
        Ok(self.graph)
    }

    /// Values already retained alongside the caller's other scratch.
    pub fn retained(&self) -> u64 {
        self.journal.as_ref().map_or(0, |j| j.work.undo_values)
    }

    /// Reserve caller scratch that must survive subsequent writes. Replaces
    /// the previous caller reservation. Direct writers own their own limits.
    pub fn reserve_scratch(&mut self, held: u64) -> Result<(), StateError> {
        if let Some(j) = &mut self.journal {
            if held > j.limit - j.work.undo_values {
                return Err(StateError::Budget("typed scratch values"));
            }
            j.other = held;
            j.work.peak_values = j.work.peak_values.max(held + j.work.undo_values);
        }
        Ok(())
    }

    /// Total currently held and space still available to a temporary visitor.
    pub fn scratch(&self) -> (u64, u64) {
        self.journal.as_ref().map_or((0, u64::MAX), |j| {
            let held = j.other + j.work.undo_values;
            (held, j.limit - held)
        })
    }

    pub fn intern(&mut self, name: &str) -> Result<TypeId, StateError> {
        if let Some(j) = &mut self.journal {
            if let Some(t) = self.graph.types.get(name) {
                return Ok(t);
            }
            j.room(1)?;
            j.record(1, None);
        }
        Ok(self.graph.types.id(name))
    }
    pub fn add_node(&mut self, kind: NodeKind, prov: Provenance) -> Result<NodeId, StateError> {
        if let Some(j) = &self.journal {
            j.room(1)?;
        }
        let n = self.graph.add_node(kind, prov)?;
        if let Some(j) = &mut self.journal {
            j.record(1, None);
        }
        Ok(n)
    }
    pub fn set_attr(&mut self, n: NodeId, t: TypeId, v: Exact) -> Result<(), StateError> {
        let Some(j) = &mut self.journal else {
            return self.graph.set_attr(n, t, v);
        };
        j.room(4)?;
        self.graph.editable_field(t)?;
        let known = self
            .graph
            .state
            .attr_index
            .get(&t)
            .is_some_and(|m| m.contains_key(&v));
        let old = self.graph.exchange_attr(n, t, v)?;
        j.record(4, Some(Undo::Attr { n, t, old, known }));
        Ok(())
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
        if let Some(j) = &self.journal {
            j.room(1)?;
        }
        self.graph.add_qualified_edge(src, rel, dst, w, q)?;
        if let Some(j) = &mut self.journal {
            j.record(1, Some(Undo::Pop(src)));
        }
        Ok(())
    }
    pub fn remove_edges(&mut self, src: NodeId, rel: TypeId) -> Result<usize, StateError> {
        let Some(j) = &mut self.journal else {
            return self.graph.remove_edges(src, rel);
        };
        self.graph.editable_field(rel)?;
        let count = self.graph.relation_edges(src, rel).len();
        let values = (count as u64)
            .checked_mul(7)
            .ok_or(StateError::Budget("typed undo values"))?;
        j.room(values)?;
        let removed = self.graph.erase_recording(src, rel)?;
        debug_assert_eq!(removed.len(), count);
        if count != 0 {
            j.record(values, Some(Undo::Insert(src, removed)));
            j.work.changes += count as u64 - 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests;
