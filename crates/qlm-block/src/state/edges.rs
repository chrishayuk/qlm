//! The typed edges: writes and reads of `knotrail::linked`.

use super::{Edge, NodeKind, StateError};
use crate::state::Graph;
use crate::state::{Incoming, NodeId, TypeId};

impl Graph {
    /// Adds an edge `src --rel--> dst`.
    pub fn add_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
    ) -> Result<(), StateError> {
        self.link_free(src, rel, dst, weight, None).map(drop)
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
        (self.link_free(src, rel, dst, weight, qualifier)).map(drop)
    }

    /// An edge of a relation that has no writer of its own, with what undoes it.
    pub(super) fn link_free(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
        qualifier: Option<TypeId>,
    ) -> Result<knotrail::linked::Change<Edge>, StateError> {
        self.editable_field(rel)?;
        self.append_edge(src, rel, dst, weight, qualifier)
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
        if self.outgoing(src).as_slice().len() >= s.budgets.max_edges {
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
            || !self.outgoing(src).of(old).next().is_some_and(|edge| {
                self.kind(edge.dst) == Some(NodeKind::Form) && edge.qualifier.is_none()
            })
        {
            return Err(StateError::Malformed("expected a lexical form link"));
        }
        if self.outgoing(src).of(new).next().is_some() {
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
            let mut found = self.outgoing(src).slots(old);
            let i = found.next().ok_or_else(|| missing.clone())?;
            if found.next().is_some() {
                return Err(missing);
            }
            (i, self.outgoing(src).as_slice()[i])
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
        self.editable_field(rel)?;
        let s = self.scope()?;
        self.writable(src)?;
        self.check(dst)?;
        if !weight.is_finite() {
            return Err(StateError::Weight);
        }
        // Checked before the old edges go, so a refusal keeps the old value.
        let others = self.outgoing(src).as_slice().len() - self.outgoing(src).of(rel).len();
        if others >= s.budgets.max_edges {
            return Err(StateError::Budget("max_edges"));
        }
        self.erase_edges(src, rel)?;
        self.append_edge(src, rel, dst, weight, None).map(drop)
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

    /// The relations that leave `n`, in Knotrail's own type (empty for a node not in the graph).
    pub fn outgoing(&self, n: NodeId) -> &knotrail::linked::Outgoing<Edge> {
        static EMPTY: knotrail::linked::Outgoing<Edge> = knotrail::linked::Outgoing::EMPTY;
        self.state.links.outgoing(n).unwrap_or(&EMPTY)
    }

    /// The relations that arrive at `n`, each with its source (empty for a node not in the graph).
    pub fn arrivals(&self, n: NodeId) -> &Incoming {
        static EMPTY: Incoming = Incoming::EMPTY;
        self.state.links.incoming(n).unwrap_or(&EMPTY)
    }

    /// Edges out of `n` with relation `rel`, in insertion order, owned so that the graph can then be written.
    pub fn edges(&self, n: NodeId, rel: TypeId) -> Vec<Edge> {
        self.outgoing(n).of(rel).copied().collect()
    }

    /// Sources of `rel` edges into `n`, in insertion order, owned so that the graph can then be written.
    pub fn incoming(&self, n: NodeId, rel: TypeId) -> Vec<NodeId> {
        self.arrivals(n).sources(rel).collect()
    }
}
