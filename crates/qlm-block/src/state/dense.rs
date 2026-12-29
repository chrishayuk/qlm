//! Dense node features: fixed-width `f64` vectors on working-graph nodes, beside the sparse features.
//!
//! A dense type is declared once per graph with its width ([`Graph::declare_dense`]). Any node, of any kind, token
//! nodes included, may then carry one vector of that type ([`Graph::set_dense`]). What produces the vectors is not
//! this module's concern: a block pass, a factorisation, a capability or a fixture are all producers, and none of them
//! defines what a dense feature is.
//!
//! The rows are stored in one [Knotrail row store](knotrail::rows::Rows) per dense type. Reading, addressing and
//! transforming them belongs to the reader. Nothing here learns.
//!
//! Rules (the typed-state rules, `crate::state` and `crate::state::region`):
//! - writes need budgets; the values stored count against [`StateBudgets::max_dense_values`] of the current scope
//!   (the innermost open region's, or the graph's);
//! - inside an open region only the region's nodes can be written;
//! - a region's discard releases its nodes' rows; a commit keeps the rows of kept nodes under their new ids and
//!   releases the others;
//! - a refused write changes nothing;
//! - values are finite. A type declared with [`Graph::declare_dense_log`] holds log-values, which may also be
//!   −∞ (the log of zero): a reader that sums or scores rows refuses such a type ([`Graph::dense_is_log`]).
//!
//! [`StateBudgets::max_dense_values`]: crate::state::StateBudgets::max_dense_values

use crate::state::Graph;
use crate::state::Remap;
use crate::state::StateError;
use crate::state::{NodeId, TypeId};
use std::collections::HashMap;

/// The dense rows of one type: contiguous, row-major, `width` values per row.
#[derive(Clone, Debug)]
pub(in crate::state) struct DenseStore {
    log: bool,
    rows: knotrail::rows::Rows<NodeId, f64>,
}

impl DenseStore {
    /// The index of the first row of a node from `start` on: the rows of the nodes of a region opened at `start`
    /// are the last ones, since nothing before a region can be written while it is open and its nodes did not exist
    /// before it opened. Found from the end, so it visits the region's rows only.
    fn region_rows(&self, start: NodeId) -> usize {
        let cut = self.rows.len()
            - self
                .rows
                .owners()
                .iter()
                .rev()
                .take_while(|&&o| o >= start)
                .count();
        debug_assert!(
            self.rows.owners()[cut..].iter().all(|&o| o >= start)
                && self.rows.owners()[..cut].iter().all(|&o| o < start),
            "a region's rows are the last ones"
        );
        cut
    }

    /// Releases the rows of nodes from `start` on that `remap` drops, and renames the kept ones. Rows of nodes from
    /// `start` on were all made after the region opened (nothing before it can be written while it is open), so only
    /// the rows from the first such row on are visited.
    fn close_region(&mut self, start: NodeId, remap: &Remap) {
        let cut = self.region_rows(start);
        if cut == self.rows.len() {
            return;
        }
        // Region remaps are injective. Detach the suffix before reusing any
        // owner ID, even when rows were written in reverse node order.
        // Retaining the two slices avoids a second uniqueness index.
        let width = self.rows.width();
        let owners = self.rows.owners()[cut..].to_vec();
        let values = self.rows.values()[cut * width..].to_vec();
        while self.rows.len() > cut {
            self.rows.pop();
        }
        for (owner, row) in owners.into_iter().zip(values.chunks_exact(width)) {
            if let Some(new) = remap.get(owner) {
                self.rows.set(new, row).expect("original row width");
            }
        }
    }
}

/// The rows of one dense type, read-only ([`Graph::dense_rows`]): row `i` is the `i`-th row written (a discarded
/// region's rows are released, so rows stay contiguous).
#[derive(Clone, Copy, Debug)]
pub struct DenseRows<'a> {
    store: &'a DenseStore,
}

impl<'a> DenseRows<'a> {
    /// Values per row.
    pub fn width(&self) -> usize {
        self.store.rows.width()
    }
    /// Number of rows.
    pub fn len(&self) -> usize {
        self.store.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.store.rows.is_empty()
    }
    /// Row `i`'s vector (panics when `i >= len()`).
    pub fn row(&self, i: usize) -> &'a [f64] {
        self.store.rows.row(i)
    }
    /// The node holding row `i`, if `i < len()`.
    pub fn owner(&self, i: usize) -> Option<NodeId> {
        self.store.rows.owners().get(i).copied()
    }
    /// The row of node `n`, if it carries the type.
    pub fn row_of(&self, n: NodeId) -> Option<usize> {
        self.store.rows.position(&n)
    }
}

/// Every dense type of one graph and the number of values stored.
#[derive(Clone, Debug, Default)]
pub(in crate::state) struct DenseState {
    stores: HashMap<TypeId, DenseStore>,
    /// Values stored over every type and node (rows × width).
    pub(in crate::state) values: usize,
}

impl DenseState {
    /// Every stored row: (its type, its node, its values), in no particular order.
    pub(in crate::state) fn rows_by_type(&self) -> impl Iterator<Item = (TypeId, NodeId, &[f64])> {
        (self.stores.iter()).flat_map(|(&t, s)| s.rows.iter().map(move |(n, row)| (t, n, row)))
    }

    /// Values stored on nodes `n` with `keep(n)`.
    /// The values held by the rows of nodes from `start` on (a region's) that `keep` keeps. Visits those rows only
    /// ([`DenseStore::region_rows`]).
    pub(in crate::state) fn values_of(
        &self,
        start: NodeId,
        keep: impl Fn(NodeId) -> bool,
    ) -> usize {
        (self.stores.values())
            .map(|s| {
                let cut = s.region_rows(start);
                s.rows.owners()[cut..].iter().filter(|&&o| keep(o)).count() * s.rows.width()
            })
            .sum()
    }

    /// Closes a region on the dense rows (see [`DenseStore::close_region`]).
    pub(in crate::state) fn close_region(&mut self, start: NodeId, remap: &Remap) {
        for s in self.stores.values_mut() {
            s.close_region(start, remap);
        }
        self.values = self.stores.values().map(|s| s.rows.values().len()).sum();
    }
}

impl Graph {
    /// Declares dense type `name` with `width` values per vector, and returns its id. Re-declaring it with the same
    /// width returns the same id; with another width, or a width of 0, it is refused.
    pub fn declare_dense(&mut self, name: &str, width: usize) -> Result<TypeId, StateError> {
        self.declare(name, width, false)
    }

    /// As [`Graph::declare_dense`], for a type of log-values: a value may also be −∞ (never NaN or +∞). A type is
    /// one or the other: re-declaring it the other way is refused.
    pub fn declare_dense_log(&mut self, name: &str, width: usize) -> Result<TypeId, StateError> {
        self.declare(name, width, true)
    }

    /// Whether dense type `t` was declared with [`Graph::declare_dense_log`].
    pub fn dense_is_log(&self, t: TypeId) -> bool {
        self.state.dense.stores.get(&t).is_some_and(|s| s.log)
    }

    fn declare(&mut self, name: &str, width: usize, log: bool) -> Result<TypeId, StateError> {
        if width == 0 {
            return Err(StateError::Malformed("a dense type of width 0"));
        }
        if let Some(t) = self.types.get(name) {
            if let Some(s) = self.state.dense.stores.get(&t) {
                return if s.rows.width() == width && s.log == log {
                    Ok(t)
                } else if s.rows.width() == width {
                    Err(StateError::Malformed(
                        "a dense type re-declared with another value range",
                    ))
                } else {
                    Err(StateError::Malformed(
                        "a dense type re-declared with another width",
                    ))
                };
            }
        }
        let t = (self.types.try_id(name)).ok_or(StateError::Budget("type names"))?;
        self.mark_write();
        self.state.dense.stores.insert(
            t,
            DenseStore {
                log,
                rows: knotrail::rows::Rows::new(width),
            },
        );
        Ok(t)
    }

    /// The width of dense type `t`, if it was declared.
    pub fn dense_width(&self, t: TypeId) -> Option<usize> {
        self.state.dense.stores.get(&t).map(|s| s.rows.width())
    }

    /// Sets node `n`'s vector of dense type `t` (replacing an earlier one). Any node kind, token nodes included.
    /// Refused, with nothing changed: no budgets, a node outside the graph or outside the open region, an undeclared
    /// type, a vector of the wrong length, a value that is not finite, or a new row beyond the scope's
    /// `max_dense_values`.
    pub fn set_dense(&mut self, n: NodeId, t: TypeId, v: &[f64]) -> Result<(), StateError> {
        let scope = self.scope()?;
        self.writable(n)?;
        let s = (self.state.dense.stores.get(&t))
            .ok_or(StateError::Malformed("an undeclared dense type"))?;
        if v.len() != s.rows.width() {
            return Err(StateError::Malformed(
                "a dense vector whose length is not its type's width",
            ));
        }
        if (v.iter()).any(|&x| !(x.is_finite() || (s.log && x == f64::NEG_INFINITY))) {
            return Err(StateError::Weight);
        }
        let new_row = s.rows.position(&n).is_none();
        if new_row
            && scope.dense_used.saturating_add(s.rows.width()) > scope.budgets.max_dense_values
        {
            return Err(StateError::Budget("max_dense_values"));
        }
        self.mark_write();
        let s = self.state.dense.stores.get_mut(&t).expect("checked");
        if s.rows.set(n, v).expect("width checked") {
            self.state.dense.values += v.len();
        }
        Ok(())
    }

    /// Whether `new_values` more dense values fit the current scope's `max_dense_values` (checked before a list of
    /// writes makes any, so a refusal leaves the graph as it was).
    pub fn room_for_dense(&self, new_values: usize) -> Result<(), StateError> {
        let scope = self.scope()?;
        match scope.dense_used.saturating_add(new_values) > scope.budgets.max_dense_values {
            true => Err(StateError::Budget("max_dense_values")),
            false => Ok(()),
        }
    }

    /// Whether dense type `t` is declared as log-values (None: not declared).
    pub fn dense_declared(&self, t: TypeId) -> Option<(usize, bool)> {
        (self.state.dense.stores.get(&t)).map(|s| (s.rows.width(), s.log))
    }

    /// Node `n`'s vector of dense type `t`, if it has one.
    pub fn dense(&self, n: NodeId, t: TypeId) -> Option<&[f64]> {
        self.state.dense.stores.get(&t)?.rows.of(&n)
    }

    /// Read-only access to the rows of dense type `t` in the order they were first written (`None`: an undeclared
    /// type). A reader that visits many rows in a known order (attention over token nodes) indexes them by row
    /// instead of looking each node up.
    pub fn dense_rows(&self, t: TypeId) -> Option<DenseRows<'_>> {
        self.state
            .dense
            .stores
            .get(&t)
            .map(|store| DenseRows { store })
    }

    /// The nodes carrying dense type `t`, in id order.
    pub fn dense_nodes(&self, t: TypeId) -> Vec<NodeId> {
        let mut v = (self.state.dense.stores.get(&t))
            .map(|s| s.rows.owners().to_vec())
            .unwrap_or_default();
        v.sort_unstable();
        v
    }

    /// Dense values stored in the graph (every type and node).
    pub fn dense_values(&self) -> usize {
        self.state.dense.values
    }
}
