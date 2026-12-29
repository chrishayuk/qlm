//! The typed edges: writes and reads of `knotrail::linked`.

use super::{Edge, NodeKind, StateError};
use crate::state::Graph;
use crate::state::{NodeId, TypeId};

impl Graph {
    /// Adds an edge `src --rel--> dst`.
    pub fn add_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
    ) -> Result<(), StateError> {
        self.add_qualified_edge(src, rel, dst, weight, None)
    }

    /// [`Graph::add_edge`] with a qualifier on the edge (see [`Edge`]); the same checks and budget.
    pub fn add_qualified_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
        qualifier: Option<TypeId>,
    ) -> Result<(), StateError> {
        self.editable_field(rel)?;
        self.append_edge(src, rel, dst, weight, qualifier).map(drop)
    }

    pub(in crate::state) fn append_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
        qualifier: Option<TypeId>,
    ) -> Result<knotrail::linked::Change<Edge>, StateError> {
        let s = self.scope()?;
        self.writable(src)?;
        self.check(dst)?;
        if !weight.is_finite() {
            return Err(StateError::Weight);
        }
        if self.out_degree(src) >= s.budgets.max_edges {
            return Err(StateError::Budget("max_edges"));
        }
        let edge = Edge {
            rel,
            dst,
            weight,
            qualifier,
        };
        let change = self.state.links.link(src, edge).expect("checked ends");
        self.changed_edge(src, rel, dst);
        self.mark_write();
        Ok(change)
    }

    /// Toggle one lexical form link in place, preserving both
    /// iteration orders. Refuse an absent, ambiguous or occupied relation.
    /// No node or edge allocation is needed, even at the edge limit.
    pub fn relabel_edge(
        &mut self,
        src: NodeId,
        old: TypeId,
        new: TypeId,
    ) -> Result<(), StateError> {
        self.editable_field(old)?;
        self.editable_field(new)?;
        use crate::state::runs::{DETACHED, FORM};
        if !matches!(
            (self.types.name(old), self.types.name(new)),
            (FORM, DETACHED) | (DETACHED, FORM)
        ) || self.kind(src) != Some(NodeKind::Token)
            || !self.relation_edges(src, old).next().is_some_and(|edge| {
                self.kind(edge.dst) == Some(NodeKind::Form) && edge.qualifier.is_none()
            })
        {
            return Err(StateError::Malformed("expected a lexical form link"));
        }
        if self.relation_edges(src, new).next().is_some() {
            return Err(StateError::Malformed(
                "expected one edge and a free relation",
            ));
        }
        self.revise_edge(src, old, |e| e.rel = new)
    }

    /// Revise one uniquely identified edge in its original position. A
    /// weight change leaves the reverse index untouched. Only a change of
    /// endpoint transfers the reverse entry to another list.
    pub(in crate::state) fn revise_edge(
        &mut self,
        src: NodeId,
        old: TypeId,
        change: impl FnOnce(&mut Edge),
    ) -> Result<(), StateError> {
        self.check(src)?;
        self.writable(src)?;
        let missing = StateError::Malformed("expected one edge and a free relation");
        let (index, before) = {
            let mut found = self.row(src).slots(old);
            let i = found.next().ok_or_else(|| missing.clone())?;
            if found.next().is_some() {
                return Err(missing);
            }
            (i, self.out_edges(src)[i])
        };
        let mut after = before;
        change(&mut after);
        self.check(after.dst)?;
        if usize::from(after.rel) >= self.types.len() || after.qualifier != before.qualifier {
            return Err(missing);
        }
        if !after.weight.is_finite() {
            return Err(StateError::Weight);
        }
        let _ = (self.state.links)
            .replace(src, index, after)
            .expect("checked ends");
        self.changed_edge(src, before.rel, before.dst);
        self.changed_edge(src, after.rel, after.dst);
        self.mark_write();
        Ok(())
    }

    /// Replaces every `rel` edge out of `src` by one edge to `dst` (an overwrite, as a slot).
    pub fn set_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
    ) -> Result<(), StateError> {
        let s = self.scope()?;
        self.writable(src)?;
        self.check(dst)?;
        if !weight.is_finite() {
            return Err(StateError::Weight);
        }
        // Checked before the old edges go, so a refusal keeps the old value.
        let others = self.out_degree(src) - self.relation_edges(src, rel).len();
        if others >= s.budgets.max_edges {
            return Err(StateError::Budget("max_edges"));
        }
        self.remove_edges(src, rel)?;
        self.add_edge(src, rel, dst, weight)
    }

    /// Removes every `rel` edge out of `src`; returns how many were removed (0 for a node not in the
    /// graph). Refused for a node outside the open region.
    pub fn remove_edges(&mut self, src: NodeId, rel: TypeId) -> Result<usize, StateError> {
        self.editable_field(rel)?;
        self.erase_edges(src, rel)
    }

    pub(in crate::state) fn erase_edges(
        &mut self,
        src: NodeId,
        rel: TypeId,
    ) -> Result<usize, StateError> {
        (self.erase_recording(src, rel)).map(|gone| gone.map_or(0, |change| change.uses()))
    }

    pub(super) fn erase_recording(
        &mut self,
        src: NodeId,
        rel: TypeId,
    ) -> Result<Option<knotrail::linked::Change<Edge>>, StateError> {
        if src >= self.nodes.len() {
            return Ok(None);
        }
        self.writable(src)?;
        let gone = self.state.links.unlink(src, rel).expect("a checked node");
        if gone.uses() == 0 {
            return Ok(None);
        }
        for edge in gone.old() {
            self.changed_edge(src, rel, edge.dst);
        }
        self.mark_write();
        Ok(Some(gone))
    }

    /// Edges out of `n` with relation `rel`, in insertion order.
    pub fn edges(&self, n: NodeId, rel: TypeId) -> Vec<Edge> {
        self.relation_edges(n, rel).copied().collect()
    }

    /// Borrow only edges of the requested relation, in insertion order.
    /// Counting or inspecting the final entry requires no temporary row.
    pub fn relation_edges(
        &self,
        n: NodeId,
        rel: TypeId,
    ) -> impl DoubleEndedIterator<Item = &Edge> + ExactSizeIterator {
        self.row(n).of(rel)
    }

    /// Borrow the requested relation types in their joint insertion order.
    /// This preserves interleaved roles and revision pins without visiting
    /// unrelated edges in the consumer.
    pub fn relations<const N: usize>(
        &self,
        n: NodeId,
        types: [TypeId; N],
    ) -> impl DoubleEndedIterator<Item = &Edge> {
        self.relation_visits(n, types.map(Some)).flatten()
    }

    /// One visit per physical edge in insertion order. Only requested
    /// relations expose an edge. A miss carries no evidence or endpoint.
    /// An absent relation id never matches.
    pub fn relation_visits<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
    ) -> impl DoubleEndedIterator<Item = Option<&Edge>> + ExactSizeIterator {
        self.relation_visits_from(n, types, 0)
    }

    /// As [`Self::relation_visits`], starting at a physical outbound
    /// edge offset. Missing nodes and offsets past the end yield nothing.
    /// Slice before filtering. Skipping mapped entries can evaluate them.
    pub fn relation_visits_from<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
        start: usize,
    ) -> impl DoubleEndedIterator<Item = Option<&Edge>> + ExactSizeIterator {
        self.row(n).visits(types, start)
    }

    /// Every edge out of `n`, in insertion order (empty for a node not in the graph).
    pub fn out_edges(&self, n: NodeId) -> &[Edge] {
        self.row(n).as_slice()
    }

    fn row(&self, n: NodeId) -> &knotrail::linked::Outgoing<Edge> {
        static EMPTY: knotrail::linked::Outgoing<Edge> = knotrail::linked::Outgoing::EMPTY;
        self.state.links.outgoing(n).unwrap_or(&EMPTY)
    }

    /// Outgoing occurrence count for scratch and traversal reservations.
    /// Includes repeats. An unknown node has no outgoing occurrences.
    pub fn out_degree(&self, n: NodeId) -> usize {
        self.out_edges(n).len()
    }

    /// Sources of `rel` edges into `n`, in insertion order.
    pub fn incoming(&self, n: NodeId, rel: TypeId) -> Vec<NodeId> {
        self.incoming_sources(n, rel).collect()
    }

    /// Reverse counterpart of [`Graph::relation_visits`]. Each matching
    /// edge yields its source, including repetitions in different roles.
    pub fn incoming_visits<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
    ) -> impl ExactSizeIterator<Item = Option<NodeId>> + '_ {
        self.reverse(n).visits(types)
    }

    /// As incoming_visits, also returning the relation of each hit.
    /// A reverse walk can then skip just the relations replaced by an edit.
    pub fn incoming_typed_visits<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
    ) -> impl ExactSizeIterator<Item = Option<(TypeId, NodeId)>> + '_ {
        self.reverse(n).typed_visits(types)
    }

    fn reverse(&self, n: NodeId) -> &crate::state::Incoming {
        static EMPTY: crate::state::Incoming = crate::state::Incoming::EMPTY;
        self.state.links.incoming(n).unwrap_or(&EMPTY)
    }

    /// Sources for one relation. The reverse index skips unrelated entries.
    pub fn incoming_sources(
        &self,
        n: NodeId,
        rel: TypeId,
    ) -> impl ExactSizeIterator<Item = NodeId> + '_ {
        self.reverse(n).sources(rel)
    }
}
