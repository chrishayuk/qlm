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
//! - **Indexes.** Exact attributes, reverse edges and typed statistical features (`crate::state::typed_features`) are
//!   re-indexed under the kept ids and released with the rest. Dense rows (`crate::state::dense`) of kept nodes are kept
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

use crate::state::Graph;
use crate::state::NodeId;
use crate::state::{StateBudgets, StateError};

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

/// Where a closed region's nodes went: a kept node's new id, `None` for a released one or one that never existed.
/// Ids before the region's start are unchanged.
pub type Remap = knotrail::compact::Renumbering;

#[derive(Clone, Debug)]
pub(in crate::state) struct OpenRegion {
    id: u64,
    start: NodeId,
    budgets: StateBudgets,
    dense_before: usize,
}

/// The scope new typed state is bounded by: the innermost open region, or the graph.
pub(in crate::state) struct Scope {
    pub(in crate::state) budgets: StateBudgets,
    /// Typed nodes already counted against `budgets.max_nodes`.
    pub(in crate::state) used: usize,
    /// Dense values already counted against `budgets.max_dense_values`.
    pub(in crate::state) dense_used: usize,
}

impl Scope {
    fn check_capacity(
        &self,
        nodes: usize,
        dense: impl FnOnce() -> usize,
    ) -> Result<(), StateError> {
        if self.used.saturating_add(nodes) > self.budgets.max_nodes {
            return Err(StateError::Budget("max_nodes"));
        }
        if self.dense_used.saturating_add(dense()) > self.budgets.max_dense_values {
            return Err(StateError::Budget("max_dense_values"));
        }
        Ok(())
    }
}

impl Graph {
    /// Opens a region bounded by `budgets` (inside the innermost open region, if any).
    pub fn open_region(&mut self, budgets: StateBudgets) -> Result<Region, StateError> {
        self.state.budgets.ok_or(StateError::NoBudgets)?;
        let id = self.state.next_region;
        self.state.next_region += 1;
        self.mark_write();
        let start = self.nodes.len();
        self.state.regions.push(OpenRegion {
            id,
            start,
            budgets,
            dense_before: self.state.dense.values,
        });
        Ok(Region { id, start })
    }

    /// Open scratch space within the remaining allowance of the current scope.
    /// Each new node gets the same per-node edge bound. Node and dense capacity
    /// already used by the caller cannot be borrowed, even temporarily.
    pub fn open_remaining_region(&mut self) -> Result<Region, StateError> {
        let scope = self.scope()?;
        scope.check_capacity(0, || 0)?;
        self.open_region(StateBudgets {
            max_nodes: scope.budgets.max_nodes - scope.used,
            max_dense_values: scope.budgets.max_dense_values - scope.dense_used,
            max_edges: scope.budgets.max_edges,
        })
    }

    /// How many regions are open.
    pub fn open_regions(&self) -> usize {
        self.state.regions.len()
    }

    /// Check a Token append after discarding exactly the given stack,
    /// innermost first. No handle is consumed. Tokens and their sequence
    /// edges cannot change while the stack is open. Use only the dense
    /// values that survive the discard when reserving the new Token rows.
    pub fn room_for_token_after_discard(
        &self,
        closing: &[&Region],
        dense: usize,
    ) -> Result<(), StateError> {
        let stack = &self.state.regions;
        if closing.len() != stack.len() {
            return Err(StateError::Malformed("incomplete region stack"));
        }
        let mut root = None;
        for (r, (index, open)) in closing.iter().zip(stack.iter().enumerate().rev()) {
            if r.id != open.id || r.start != open.start {
                return Err(StateError::Malformed("wrong region for discard"));
            }
            let outer = self.scope_outside(index)?;
            outer.check_capacity(0, || 0)?;
            root = Some(outer);
        }
        let root = match root {
            Some(scope) => scope,
            None => self.scope()?,
        };
        if let Some(n) = self.current() {
            if self.outgoing(n).as_slice().len() >= root.budgets.max_edges {
                return Err(StateError::Budget("max_edges"));
            }
        }
        root.check_capacity(0, || dense)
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
        let outer = self.scope_outside(self.state.regions.len() - 1)?;
        // Nothing changes here, so every refusal below still leaves the region open. A closure the enclosing scope
        // has no room for is refused before its table of new ids is made.
        use knotrail::compact::{keep_at_most, NotKept};
        let room = outer.budgets.max_nodes.saturating_sub(outer.used);
        let remap = keep_at_most(room, start..end, keep, |n, reach| self.reaches(n, reach))
            .map_err(|refused| match refused {
                NotKept::TooMany => StateError::Budget("max_nodes"),
                _ => StateError::Malformed("a kept node outside the region"),
            })?;
        // The kept nodes must fit the enclosing scope (checked before anything changes).
        outer.check_capacity(remap.kept(), || {
            (self.state.dense).values_of(start, |n| remap.get(n).is_some())
        })?;
        if remap
            .moves()
            .any(|(n, _)| self.outgoing(n).as_slice().len() > outer.budgets.max_edges)
        {
            return Err(StateError::Budget("max_edges"));
        }
        (self.state.links.close(&remap)).expect("a closed region that only it refers to");
        (self.state.attrs.close(&remap)).expect("a closed region that only it refers to");
        self.state.dense.close_region(start, &remap);
        // Unindex every region node, then put the kept ones back under their new ids.
        for n in start..end {
            self.unindex_node(n);
        }
        let region: Vec<crate::state::node::Node> = self.nodes.drain(start..).collect();
        for (i, node) in region.into_iter().enumerate() {
            if remap.get(start + i).is_none() {
                continue;
            }
            self.nodes.push(node);
        }
        for n in start..self.nodes.len() {
            self.index_node(n);
        }
        self.state.regions.pop();
        self.mark_write();
        Ok(remap)
    }

    /// Reports the nodes `n` points at: edge targets and `Ref` attributes.
    fn reaches(&self, n: NodeId, reach: &mut dyn FnMut(NodeId)) {
        self.state.links.reaches(n, reach);
        self.state.attrs.reaches(n, reach);
    }

    /// The scope typed writes are bounded by now.
    pub(in crate::state) fn scope(&self) -> Result<Scope, StateError> {
        let b = self.state.budgets.ok_or(StateError::NoBudgets)?;
        Ok(match self.state.regions.last() {
            Some(o) => Scope {
                budgets: o.budgets,
                used: self.nodes.len() - o.start,
                dense_used: self.state.dense.values - o.dense_before,
            },
            None => Scope {
                budgets: b,
                used: self.nodes.len() - self.token_nodes().len(),
                dense_used: self.state.dense.values,
            },
        })
    }

    /// Regions contain only typed nodes. No token can be appended while
    /// any region is open, so all token IDs precede the outermost start.
    fn scope_outside(&self, index: usize) -> Result<Scope, StateError> {
        let b = self.state.budgets.ok_or(StateError::NoBudgets)?;
        let inner = &self.state.regions[index];
        Ok(match index.checked_sub(1).map(|d| &self.state.regions[d]) {
            Some(o) => Scope {
                budgets: o.budgets,
                used: inner.start - o.start,
                dense_used: inner.dense_before - o.dense_before,
            },
            None => Scope {
                budgets: b,
                used: inner.start - self.token_nodes().len(),
                dense_used: inner.dense_before,
            },
        })
    }

    /// Refuses a write to `n` outside the innermost open region.
    pub(in crate::state) fn writable(&self, n: NodeId) -> Result<(), StateError> {
        if n >= self.nodes.len() {
            return Err(StateError::NoNode(n));
        }
        match self.state.regions.last() {
            Some(o) if n < o.start => Err(StateError::Malformed("a write outside the open region")),
            _ => Ok(()),
        }
    }
}
