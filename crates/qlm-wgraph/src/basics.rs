//! The working graph's basic types and numerical contracts (formerly the qlm-core crate).
//!
//! These belong to the working-graph subsystem (this crate and its bindings), not to the
//! whole engine: the computation track (`qlm-alu` onwards) does not depend on them. Every
//! user of the working graph agrees on these definitions: what a feature value
//! is, how feature types are named, and the computational budgets. The budgets
//! limit work per prediction, never stored context ("limit computation, not
//! context").

/// A feature value within a feature type: a token id, a class id, a position, or an
/// interned id for a composite value. Types give values their meaning; two types may
/// use the same integer for different things.
pub type Value = i64;

/// A token id. The end-of-sentence token is `vocab_size` (one past the last word).
pub type Token = i64;

/// An index of a node in a working graph (one node per token occurrence).
pub type NodeId = usize;

/// An interned feature type ("w", "c", "ps", "ss", "p1", "p1b", ...).
pub type TypeId = u16;

/// Result budgets: bound what an operation produces (addressed nodes kept, features written).
/// They do not bound the work of finding the addressed nodes, which grows with the number
/// of matching earlier nodes (see docs/DESIGN.md).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budgets {
    /// Addressed nodes kept per operation (the highest-scored).
    pub max_addr: usize,
    /// Written features kept per node per type.
    pub max_feat: usize,
    /// Written features below this weight are dropped (their mass recorded as discarded).
    pub prune: f64,
    /// Nodes an operation may address, counted back from the query (a benchmarking
    /// constraint, not architecture; stored context is unbounded).
    pub max_nodes: usize,
}

impl Default for Budgets {
    /// The values registered in QLM-WORKING-GRAPH-001 (v4/wgraph.py).
    fn default() -> Self {
        Budgets {
            max_addr: 64,
            max_feat: 16,
            prune: 0.01,
            max_nodes: 4096,
        }
    }
}

/// Smoothing constants shared with the Python reference (v4/wgraph.py).
pub mod smoothing {
    /// Successor read-out smoothing towards the unigram.
    pub const BETA: f64 = 1.0;
    /// Lift smoothing towards the base hit rate.
    pub const ALPHA: f64 = 5.0;
}

/// The original feature types every node carries, in this order.
pub const ORIGINAL: [&str; 4] = ["w", "c", "ps", "ss"];

/// Position in sentence and sentence in story are capped at these values.
pub const PS_CAP: i64 = 6;
pub const SS_CAP: i64 = 3;

/// Python's built-in `sum()` over floats (CPython 3.12+): Neumaier-compensated summation,
/// the compensation added once at the end. The reference uses `sum()` for totals; plain
/// `+=` accumulations elsewhere are matched with plain addition.
pub fn py_sum<I: IntoIterator<Item = f64>>(xs: I) -> f64 {
    let mut it = xs.into_iter();
    let mut f = match it.next() {
        Some(x) => 0.0 + x,
        None => return 0.0,
    };
    let mut c = 0.0f64;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}
