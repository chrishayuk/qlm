//! Dense node features: fixed-width `f64` vectors on working-graph nodes, beside the sparse features.
//!
//! A dense type is declared once per graph with its width ([`Graph::declare_dense`]). Any node, of any kind, token
//! nodes included, may then carry one vector of that type ([`Graph::set_dense`]). What produces the vectors is not
//! this module's concern: a block pass, a factorisation, a capability or a fixture are all producers, and none of them
//! defines what a dense feature is.
//!
//! Concerns are separate:
//! - **storage** (here): per type, one contiguous row-major `Vec<f64>` and a node → row map;
//! - **addressing**: [`crate::dense_address::DenseBilinear`], under the common [`crate::Address`] contract;
//! - **reading**: [`Graph::read_dense`], a weighted sum of vectors (weights from [`crate::normalise`]);
//! - **transformation**: [`crate::linalg::Matrix::apply`], with the write-back [`Graph::set_dense_transformed`].
//!
//! Nothing here learns.
//!
//! Rules (the typed-state rules, `crate::state` and `crate::region`):
//! - writes need budgets; the values stored count against [`StateBudgets::max_dense_values`] of the current scope
//!   (the innermost open region's, or the graph's);
//! - inside an open region only the region's nodes can be written;
//! - a region's discard releases its nodes' rows; a commit keeps the rows of kept nodes under their new ids and
//!   releases the others;
//! - a refused write changes nothing;
//! - values are finite. A type declared with [`Graph::declare_dense_log`] holds log-values, which may also be
//!   −∞ (the log of zero): it can be stored and read back, but not summed ([`Graph::read_dense`]) or addressed
//!   ([`crate::dense_address::DenseBilinear`]), where −∞ has no meaning.
//!
//! Dense features are never read by token prediction ([`Graph::run`], [`Graph::address`]): writing them on token
//! nodes leaves every prediction unchanged.
//!
//! [`StateBudgets::max_dense_values`]: crate::StateBudgets::max_dense_values

use crate::basics::{NodeId, TypeId};
use crate::linalg::Matrix;
use crate::region::Remap;
use crate::state::StateError;
use crate::Graph;
use std::collections::HashMap;

/// The dense rows of one type: contiguous, row-major, `width` values per row.
#[derive(Clone, Debug)]
pub(crate) struct DenseStore {
    width: usize,
    /// Log-values: −∞ is a value.
    log: bool,
    data: Vec<f64>,
    /// Row → the node that holds it.
    owners: Vec<NodeId>,
    /// Node → its row.
    rows: HashMap<NodeId, usize>,
}

impl DenseStore {
    fn get(&self, n: NodeId) -> Option<&[f64]> {
        let r = *self.rows.get(&n)?;
        Some(&self.data[r * self.width..(r + 1) * self.width])
    }

    /// The index of the first row of a node from `start` on: the rows of the nodes of a region opened at `start`
    /// are the last ones, since nothing before a region can be written while it is open and its nodes did not exist
    /// before it opened. Found from the end, so it visits the region's rows only.
    fn region_rows(&self, start: NodeId) -> usize {
        let cut = self.owners.len()
            - self
                .owners
                .iter()
                .rev()
                .take_while(|&&o| o >= start)
                .count();
        debug_assert!(
            self.owners[cut..].iter().all(|&o| o >= start)
                && self.owners[..cut].iter().all(|&o| o < start),
            "a region's rows are the last ones"
        );
        cut
    }

    /// Releases the rows of nodes from `start` on that `remap` drops, and renames the kept ones. Rows of nodes from
    /// `start` on were all made after the region opened (nothing before it can be written while it is open), so only
    /// the rows from the first such row on are visited.
    fn close_region(&mut self, start: NodeId, remap: &Remap) {
        let cut = self.region_rows(start);
        if cut == self.owners.len() {
            return;
        }
        let w = self.width;
        let owners: Vec<NodeId> = self.owners.drain(cut..).collect();
        let data: Vec<f64> = self.data.drain(cut * w..).collect();
        for o in &owners {
            self.rows.remove(o);
        }
        for (i, &o) in owners.iter().enumerate() {
            let Some(new) = remap.get(o) else { continue };
            self.rows.insert(new, self.owners.len());
            self.owners.push(new);
            self.data.extend_from_slice(&data[i * w..(i + 1) * w]);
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
        self.store.width
    }
    /// Number of rows.
    pub fn len(&self) -> usize {
        self.store.owners.len()
    }
    pub fn is_empty(&self) -> bool {
        self.store.owners.is_empty()
    }
    /// Row `i`'s vector (panics when `i >= len()`).
    pub fn row(&self, i: usize) -> &'a [f64] {
        let w = self.store.width;
        &self.store.data[i * w..(i + 1) * w]
    }
    /// The node holding row `i`, if `i < len()`.
    pub fn owner(&self, i: usize) -> Option<NodeId> {
        self.store.owners.get(i).copied()
    }
    /// The row of node `n`, if it carries the type.
    pub fn row_of(&self, n: NodeId) -> Option<usize> {
        self.store.rows.get(&n).copied()
    }
}

/// Every dense type of one graph and the number of values stored.
#[derive(Clone, Debug, Default)]
pub(crate) struct DenseState {
    revision: u64,
    stores: HashMap<TypeId, DenseStore>,
    /// Values stored over every type and node (rows × width).
    pub(crate) values: usize,
}

impl DenseState {
    /// Every stored row: (its type, its node, its values), in no particular order.
    pub(crate) fn rows_by_type(&self) -> impl Iterator<Item = (TypeId, NodeId, &[f64])> {
        (self.stores.iter()).flat_map(|(&t, s)| {
            (s.owners.iter().enumerate())
                .map(move |(r, &n)| (t, n, &s.data[r * s.width..(r + 1) * s.width]))
        })
    }

    /// Values stored on nodes `n` with `keep(n)`.
    /// The values held by the rows of nodes from `start` on (a region's) that `keep` keeps. Visits those rows only
    /// ([`DenseStore::region_rows`]).
    pub(crate) fn values_of(&self, start: NodeId, keep: impl Fn(NodeId) -> bool) -> usize {
        (self.stores.values())
            .map(|s| {
                let cut = s.region_rows(start);
                s.owners[cut..].iter().filter(|&&o| keep(o)).count() * s.width
            })
            .sum()
    }

    /// Closes a region on the dense rows (see [`DenseStore::close_region`]).
    pub(crate) fn close_region(&mut self, start: NodeId, remap: &Remap) {
        for s in self.stores.values_mut() {
            s.close_region(start, remap);
        }
        self.values = self.stores.values().map(|s| s.data.len()).sum();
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

    /// Change detector for successful declarations and writes outside temporary
    /// regions, including same-width replacement. Compare only within a graph
    /// across one request. It is not part of the logical state used by replay.
    pub fn dense_revision(&self) -> u64 {
        self.state.dense.revision
    }

    fn declare(&mut self, name: &str, width: usize, log: bool) -> Result<TypeId, StateError> {
        if width == 0 {
            return Err(StateError::Malformed("a dense type of width 0"));
        }
        if let Some(t) = self.types.get(name) {
            if let Some(s) = self.state.dense.stores.get(&t) {
                return if s.width == width && s.log == log {
                    Ok(t)
                } else if s.width == width {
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
        let t = self.types.id(name);
        self.state.dense.revision = self.state.dense.revision.wrapping_add(1);
        self.state.dense.stores.insert(
            t,
            DenseStore {
                width,
                log,
                data: Vec::new(),
                owners: Vec::new(),
                rows: HashMap::new(),
            },
        );
        Ok(t)
    }

    /// The width of dense type `t`, if it was declared.
    pub fn dense_width(&self, t: TypeId) -> Option<usize> {
        self.state.dense.stores.get(&t).map(|s| s.width)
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
        if v.len() != s.width {
            return Err(StateError::Malformed(
                "a dense vector whose length is not its type's width",
            ));
        }
        if (v.iter()).any(|&x| !(x.is_finite() || (s.log && x == f64::NEG_INFINITY))) {
            return Err(StateError::Weight);
        }
        let new_row = !s.rows.contains_key(&n);
        if new_row && scope.dense_used.saturating_add(s.width) > scope.budgets.max_dense_values {
            return Err(StateError::Budget("max_dense_values"));
        }
        if self.state.regions.is_empty() {
            self.state.dense.revision = self.state.dense.revision.wrapping_add(1);
        }
        let s = self.state.dense.stores.get_mut(&t).expect("checked");
        match s.rows.get(&n) {
            Some(&r) => s.data[r * s.width..(r + 1) * s.width].copy_from_slice(v),
            None => {
                s.rows.insert(n, s.owners.len());
                s.owners.push(n);
                s.data.extend_from_slice(v);
                self.state.dense.values += v.len();
            }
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
        (self.state.dense.stores.get(&t)).map(|s| (s.width, s.log))
    }

    /// Node `n`'s vector of dense type `t`, if it has one.
    pub fn dense(&self, n: NodeId, t: TypeId) -> Option<&[f64]> {
        self.state.dense.stores.get(&t)?.get(n)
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
            .map(|s| s.owners.clone())
            .unwrap_or_default();
        v.sort_unstable();
        v
    }

    /// Dense values stored in the graph (every type and node).
    pub fn dense_values(&self) -> usize {
        self.state.dense.values
    }

    /// `Σ w_j x_j`: the weighted sum of the nodes' type-`t` vectors, summed in the order given (no weights: the zero
    /// vector). The weights are used as given; normalising them is a separate step ([`crate::normalise`]). Refused: an
    /// undeclared type, a type of log-values, a node without a vector of that type, a weight that is not finite.
    pub fn read_dense(&self, weights: &[(NodeId, f64)], t: TypeId) -> Result<Vec<f64>, StateError> {
        let s = (self.state.dense.stores.get(&t))
            .ok_or(StateError::Malformed("an undeclared dense type"))?;
        if s.log {
            return Err(StateError::Malformed("a weighted sum of log-values"));
        }
        let width = s.width;
        let mut out = vec![0.0; width];
        // nodes are often read in the order their rows were written (a sentence's tokens): the
        // row after the previous one is tried first, by its owner, before the node -> row map
        let mut next = 0;
        for &(n, w) in weights {
            if !w.is_finite() {
                return Err(StateError::Weight);
            }
            let r = match s.owners.get(next) {
                Some(&o) if o == n => next,
                _ => *(s.rows.get(&n))
                    .ok_or(StateError::Malformed("a read node without the dense type"))?,
            };
            next = r + 1;
            for (o, &xi) in out.iter_mut().zip(&s.data[r * width..(r + 1) * width]) {
                *o += w * xi;
            }
        }
        Ok(out)
    }

    /// Transforms `x` by `m` (`x · M`) and writes the result as node `n`'s vector of type `out`, where later
    /// addressing and reads find it. Refused as [`Matrix::apply`] and [`Graph::set_dense`] refuse.
    pub fn set_dense_transformed(
        &mut self,
        n: NodeId,
        out: TypeId,
        m: &Matrix,
        x: &[f64],
    ) -> Result<(), StateError> {
        let y = m.apply(x)?;
        self.set_dense(n, out, &y)
    }
}
