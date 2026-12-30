//! Scoped regions of the working graph: bounded lifetimes for temporary computation.
//!
//! A question, a hypothesis or a search opens a **region** on the document's graph. The nodes made while it is
//! open (candidate derivations, alternative bindings, intermediate results) belong to it. Closing the region
//! either **keeps** all of them in the enclosing scope or **discards** all of them, which releases their storage.
//! No mechanism needs a private graph to hold its temporary state.
//!
//! Contracts:
//! - **Lifetime.** Regions nest, and only the innermost one can be closed. A region's nodes occupy the ids from
//!   its start to the end of the graph. Token nodes ([`Graph::add`]) cannot be added while a region is open.
//! - **Isolation.** While a region is open, only its own nodes can be written: attributes, edges out of them,
//!   provenance and model references. Its nodes may *point* at nodes outside it (an edge, a [`Value::Ref`]
//!   attribute), but nothing outside can change. Every reference to a node outside the region therefore stays
//!   valid whatever happens to the region.
//! - **Identity.** Closing a region never renames a node. A kept node has the id it was made with. The id of a
//!   discarded node means nothing afterwards, and a later node may be given it.
//! - **Bounds.** A region has its own [`StateBudgets`] (nodes made in it, edges out of each of its nodes, dense
//!   values on its nodes). A region that is kept must also fit the enclosing scope's budgets (the enclosing
//!   region's, or the graph's). If it does not, nothing changes and the region stays open.
//!
//! [`Value::Ref`]: qlm_alu::Value::Ref

use crate::state::Graph;
use crate::state::NodeId;
use crate::state::{StateBudgets, StateError};
use knotrail::compact::keep;

/// An open region. Close it with [`Graph::keep_region`] or [`Graph::discard_region`]. A handle whose region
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

    /// Releases every node of the innermost region `r`, with its attributes, edges and rows.
    pub fn discard_region(&mut self, r: &Region) -> Result<(), StateError> {
        let start = self.innermost(r)?.start;
        let nothing = keep(start..self.len(), &[], |_, _| {}).expect("nothing is kept");
        (self.state.links.close(&nothing)).expect("only the region refers to its nodes");
        (self.state.attrs.close(&nothing)).expect("only the region refers to its nodes");
        self.state.dense.release_from(start);
        for n in start..self.nodes.len() {
            self.unindex_node(n);
        }
        self.nodes.truncate(start);
        self.end_region();
        Ok(())
    }

    /// Closes the innermost region `r` and leaves everything in it to the enclosing scope, in place: every id still
    /// names its node. The region must fit that scope. A refusal leaves the graph and the region as they were.
    pub fn keep_region(&mut self, r: &Region) -> Result<(), StateError> {
        let open = self.innermost(r)?;
        let outer = self.scope_outside(self.state.regions.len() - 1)?;
        let made = open.start..self.len();
        outer.check_capacity(made.len(), || self.state.dense.values - open.dense_before)?;
        for n in made {
            if self.outgoing(n).as_slice().len() > outer.budgets.max_edges {
                return Err(StateError::Budget("max_edges"));
            }
        }
        self.end_region();
        Ok(())
    }

    /// Region `r`, if it is the innermost open one.
    fn innermost(&self, r: &Region) -> Result<&OpenRegion, StateError> {
        let open = &self.state.regions;
        match open.last() {
            Some(o) if o.id == r.id => Ok(o),
            _ if open.iter().any(|o| o.id == r.id) => Err(StateError::Malformed(
                "a region closed before the regions inside it",
            )),
            _ => Err(StateError::Malformed("a region that is not open")),
        }
    }

    fn end_region(&mut self) {
        self.state.regions.pop();
        self.mark_write();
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
