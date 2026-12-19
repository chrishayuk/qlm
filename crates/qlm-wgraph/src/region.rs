//! Scoped regions of the working graph: bounded lifetimes for temporary computation.
//!
//! A question, a hypothesis or a search opens a **region** on the document's graph. The nodes made while it is
//! open (candidate derivations, alternative bindings, intermediate results) belong to it. Closing the region
//! either **commits** selected nodes into the enclosing scope or **discards** the rest, which releases their
//! storage. No mechanism needs a private graph to hold its temporary state.
//!
//! Contracts:
//! - **Lifetime.** Regions nest, and only the innermost one can be closed. A region's nodes occupy the ids from
//!   its start, so closing it truncates the graph there. Token nodes ([`Graph::add`]) cannot be added while a
//!   region is open.
//! - **Isolation.** While a region is open, only its own nodes can be written: attributes, edges out of them,
//!   provenance and model references. Its nodes may *point* at nodes outside it (an edge, a [`Value::Ref`]
//!   attribute), but nothing outside can change. Every reference to a node outside the region therefore stays
//!   valid whatever happens to the region.
//! - **Indexes.** Exact attributes, reverse edges and typed statistical features (`crate::typed_features`) are
//!   re-indexed under the kept ids and released with the rest. Dense rows (`crate::dense`) of kept nodes are kept
//!   under the new ids; the others are released.
//! - **Reference validity.** A commit keeps the selected nodes and everything they reach inside the region,
//!   through edges and `Ref` attributes. A kept node never points at a released one. Kept nodes are compacted, in
//!   their original order, to the ids from the region's start. [`Remap`] translates the region's ids, and the
//!   edges and `Ref` attributes of kept nodes are rewritten with it. An id of a released node means nothing after
//!   the close. It may be reused by a later node.
//! - **Provenance.** A kept node keeps its provenance, its model reference and its `derived_from`-style edges,
//!   because the closure keeps what it was derived from.
//! - **Bounds.** A region has its own [`StateBudgets`] (nodes made in it, edges out of each of its nodes, dense
//!   values on its nodes). A commit must also fit the enclosing scope's budgets (the enclosing region's, or the
//!   graph's). A refused commit changes nothing, and the region stays open.

use crate::basics::NodeId;
use crate::state::{StateBudgets, StateError};
use crate::Graph;
use qlm_alu::Value;
use std::collections::BTreeSet;

/// An open region. Close it with [`Graph::commit_region`] or [`Graph::discard_region`]. A handle whose region
/// was closed is refused.
#[derive(Debug, PartialEq, Eq)]
pub struct Region {
    id: u64,
    start: NodeId,
}

impl Region {
    /// The first node id of the region (nodes made in it have ids from here).
    pub fn start(&self) -> NodeId {
        self.start
    }
}

/// Where a closed region's nodes went: a kept node's new id, `None` for a released one. Ids before the region's
/// start are unchanged.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Remap {
    start: NodeId,
    map: Vec<Option<NodeId>>,
}

impl Remap {
    /// The id node `n` has after the close (`None` if it was released or never existed).
    pub fn get(&self, n: NodeId) -> Option<NodeId> {
        if n < self.start {
            Some(n)
        } else {
            self.map.get(n - self.start).copied().flatten()
        }
    }

    /// How many of the region's nodes were kept.
    pub fn kept(&self) -> usize {
        self.map.iter().filter(|m| m.is_some()).count()
    }

    /// How many were released.
    pub fn released(&self) -> usize {
        self.map.len() - self.kept()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OpenRegion {
    id: u64,
    start: NodeId,
    budgets: StateBudgets,
    typed_before: usize,
    dense_before: usize,
}

/// The scope new typed state is bounded by: the innermost open region, or the graph.
pub(crate) struct Scope {
    pub(crate) budgets: StateBudgets,
    /// Typed nodes already counted against `budgets.max_nodes`.
    pub(crate) used: usize,
    /// Dense values already counted against `budgets.max_dense_values`.
    pub(crate) dense_used: usize,
}

impl Graph {
    /// Opens a region bounded by `budgets` (inside the innermost open region, if any).
    pub fn open_region(&mut self, budgets: StateBudgets) -> Result<Region, StateError> {
        self.state.budgets.ok_or(StateError::NoBudgets)?;
        let id = self.state.next_region;
        self.state.next_region += 1;
        let start = self.nodes.len();
        self.state.regions.push(OpenRegion {
            id,
            start,
            budgets,
            typed_before: self.state.typed_nodes,
            dense_before: self.state.dense.values,
        });
        Ok(Region { id, start })
    }

    /// How many regions are open.
    pub fn open_regions(&self) -> usize {
        self.state.regions.len()
    }

    /// Releases every node of the innermost region `r`.
    pub fn discard_region(&mut self, r: &Region) -> Result<Remap, StateError> {
        self.commit_region(r, &[])
    }

    /// Closes the innermost region `r`, keeping `keep` and everything they reach inside it (edges and `Ref`
    /// attributes) and releasing the rest. All or nothing: a refusal leaves the graph and the region as they were.
    pub fn commit_region(&mut self, r: &Region, keep: &[NodeId]) -> Result<Remap, StateError> {
        let open = match self.state.regions.last() {
            Some(o) if o.id == r.id => o.clone(),
            _ if self.state.regions.iter().any(|o| o.id == r.id) => {
                return Err(StateError::Malformed(
                    "a region closed before the regions inside it",
                ))
            }
            _ => return Err(StateError::Malformed("a region that is not open")),
        };
        let (start, end) = (open.start, self.nodes.len());
        let mut kept: BTreeSet<NodeId> = BTreeSet::new();
        let mut work: Vec<NodeId> = Vec::new();
        for &n in keep {
            if n < start || n >= end {
                return Err(StateError::Malformed("a kept node outside the region"));
            }
            if kept.insert(n) {
                work.push(n);
            }
        }
        while let Some(n) = work.pop() {
            for m in self.reaches(n) {
                if m >= start && m < end && kept.insert(m) {
                    work.push(m);
                }
            }
        }
        // The kept nodes must fit the enclosing scope (checked before anything changes).
        let outer = self.scope_outside(open.typed_before, open.dense_before)?;
        if outer.used.saturating_add(kept.len()) > outer.budgets.max_nodes {
            return Err(StateError::Budget("max_nodes"));
        }
        let kept_dense = (self.state.dense).values_of(start, |n| kept.contains(&n));
        if outer.dense_used.saturating_add(kept_dense) > outer.budgets.max_dense_values {
            return Err(StateError::Budget("max_dense_values"));
        }
        if kept
            .iter()
            .any(|&n| self.nodes[n].edges.len() > outer.budgets.max_edges)
        {
            return Err(StateError::Budget("max_edges"));
        }
        let mut map: Vec<Option<NodeId>> = vec![None; end - start];
        for (i, &n) in kept.iter().enumerate() {
            map[n - start] = Some(start + i);
        }
        let remap = Remap { start, map };
        self.state.dense.close_region(start, &remap);
        // Unindex every region node, then put the kept ones back under their new ids.
        for n in start..end {
            self.unindex_typed_features(n);
        }
        let region: Vec<crate::node::Node> = self.nodes.drain(start..).collect();
        for (i, node) in region.iter().enumerate() {
            self.unindex(start + i, node);
        }
        for (i, mut node) in region.into_iter().enumerate() {
            if remap.map[i].is_none() {
                continue;
            }
            for e in node.edges.iter_mut() {
                e.dst = remap
                    .get(e.dst)
                    .expect("the closure keeps every edge target");
            }
            for v in node.attrs.values_mut() {
                if let Value::Ref(x) = v {
                    if let Some(new) = x.index().and_then(|j| remap.get(j)) {
                        *x = qlm_alu::NodeId::from_index(new);
                    }
                }
            }
            let n = self.nodes.len();
            self.nodes.push(node);
            self.reindex(n);
            self.index_typed_features(n);
        }
        self.state.typed_nodes = open.typed_before + kept.len();
        self.state.regions.pop();
        Ok(remap)
    }

    /// The nodes `n` points at: edge targets and `Ref` attributes.
    fn reaches(&self, n: NodeId) -> Vec<NodeId> {
        let node = &self.nodes[n];
        let refs = node.attrs.values().filter_map(|v| match v {
            Value::Ref(x) => x.index(),
            _ => None,
        });
        node.edges.iter().map(|e| e.dst).chain(refs).collect()
    }

    fn unindex(&mut self, n: NodeId, node: &crate::node::Node) {
        for (t, v) in &node.attrs {
            if let Some(m) = self.state.attr_index.get_mut(t) {
                if let Some(set) = m.get_mut(v) {
                    set.remove(&n);
                    if set.is_empty() {
                        m.remove(v);
                    }
                }
            }
        }
        for e in &node.edges {
            if let Some(v) = self.state.incoming.get_mut(&e.dst) {
                if let Some(i) = v.iter().position(|&(r, s)| r == e.rel && s == n) {
                    v.remove(i);
                }
                if v.is_empty() {
                    self.state.incoming.remove(&e.dst);
                }
            }
        }
    }

    fn reindex(&mut self, n: NodeId) {
        let node = &self.nodes[n];
        for (t, v) in &node.attrs {
            (self.state.attr_index.entry(*t).or_default())
                .entry(v.clone())
                .or_default()
                .insert(n);
        }
        for e in &node.edges {
            self.state
                .incoming
                .entry(e.dst)
                .or_default()
                .push((e.rel, n));
        }
    }

    /// The scope typed writes are bounded by now.
    pub(crate) fn scope(&self) -> Result<Scope, StateError> {
        let b = self.state.budgets.ok_or(StateError::NoBudgets)?;
        Ok(match self.state.regions.last() {
            Some(o) => Scope {
                budgets: o.budgets,
                used: self.state.typed_nodes - o.typed_before,
                dense_used: self.state.dense.values - o.dense_before,
            },
            None => Scope {
                budgets: b,
                used: self.state.typed_nodes,
                dense_used: self.state.dense.values,
            },
        })
    }

    /// The scope enclosing the innermost region (whose typed and dense counts began at `typed_before` and
    /// `dense_before`).
    fn scope_outside(&self, typed_before: usize, dense_before: usize) -> Result<Scope, StateError> {
        let b = self.state.budgets.ok_or(StateError::NoBudgets)?;
        let depth = self.state.regions.len();
        Ok(match depth.checked_sub(2).map(|d| &self.state.regions[d]) {
            Some(o) => Scope {
                budgets: o.budgets,
                used: typed_before - o.typed_before,
                dense_used: dense_before - o.dense_before,
            },
            None => Scope {
                budgets: b,
                used: typed_before,
                dense_used: dense_before,
            },
        })
    }

    /// Refuses a write to `n` outside the innermost open region.
    pub(crate) fn writable(&self, n: NodeId) -> Result<(), StateError> {
        if n >= self.nodes.len() {
            return Err(StateError::NoNode(n));
        }
        match self.state.regions.last() {
            Some(o) if n < o.start => Err(StateError::Malformed("a write outside the open region")),
            _ => Ok(()),
        }
    }
}

/// A detached, read-only benchmark input. Never transplant it into a live session
/// whose external cursors, log and handles refer to the original numbering.
#[cfg(feature = "test-permutation")]
impl Graph {
    pub fn permuted_for_test(&self, ids: &[NodeId]) -> Result<Self, StateError> {
        let bad = StateError::Malformed("expected a closed graph and a bijection");
        if self.open_regions() != 0
            || ids.len() != self.len()
            || ids
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .ne(0..self.len())
        {
            return Err(bad);
        }
        let mut out = self.clone();
        out.permute_sparse_index(ids)?;
        let remap = Remap {
            start: 0,
            map: ids.iter().copied().map(Some).collect(),
        };
        out.state.dense.close_region(0, &remap);
        out.current = self.current.map(|n| ids[n]);
        out.token_nodes = self.token_nodes.iter().map(|&n| ids[n]).collect();
        out.state.attr_index.clear();
        out.state.incoming.clear();
        out.state.typed_index.clear();
        for (old, &new) in ids.iter().enumerate() {
            let mut node = self.nodes[old].clone();
            for e in &mut node.edges {
                e.dst = ids[e.dst];
            }
            for v in node.attrs.values_mut() {
                if let Value::Ref(r) = v {
                    *r = qlm_alu::NodeId::from_index(ids[self.resolve(*r).ok_or(bad.clone())?]);
                }
            }
            out.nodes[new] = node;
            out.reindex(new);
            if self.kind(old) != Some(crate::NodeKind::Token) {
                out.index_typed_features(new);
            }
        }
        Ok(out)
    }
}
