//! The Q-LM working graph. [`Graph::typed`] builds bounded document state
//! without a statistical program. The historical WG-001 and WG-002 callers
//! supply a [`Program`] to [`Graph::from_program`] for lift passes and readout.
//!
//! One node per token occurrence. Each node carries sparse weighted features by type:
//! the original types ("w" word, "c" class, "ps" position in sentence, "ss" sentence in
//! story) and written types ("p{p}" a pass's result on the current node, "p{p}b" its
//! causal revision of the addressed nodes). An inverted index maps (type, value) to the
//! nodes holding it.
//!
//! An operation (q, k, v) addresses earlier nodes: the current node's q-features meet the
//! earlier nodes' k-features through a learned lift table. It reads v ("w": the addressed
//! nodes' words, or "succ": their successors) and writes the result onto the current node.
//!
//! This crate is a port of the Python reference, `q-lm/v4/wgraph.py`, and must agree with
//! it exactly. Floating-point sums are taken in the reference's order: every map here
//! preserves insertion order, as Python dicts do. Equal addressing scores at the
//! `max_addr` cut are broken by node index, matching the reference with `TIE = "node"`.

//! Layout: [`basics`] (the working graph's ids, feature values, budgets, smoothing constants and
//! `py_sum`), [`node`] (feature storage), [`ops`] (operations and the shared model: `Op`, `Program`),
//! [`lift`] (lift tables and counting), [`graph`] (the working graph), [`decoder`] (the signed
//! log-linear decoder over the graph's and other evidence, with its Newton fitting). The
//! numerical rule for Python-compatible sums is [`crate::basics::py_sum`].

pub mod address;
pub mod admission;
pub mod basics;
pub mod bench_data;
pub mod compare;
pub mod decay;
pub mod decoder;
pub mod dense;
pub mod dense_address;
pub mod factorise;
pub mod graph;
pub mod lift;
pub mod linalg;
pub mod node;
pub mod occurrence;
pub mod ops;
pub mod path;
pub mod policies;
pub mod region;
pub mod sequence;
pub mod state;
pub mod typed_features;

pub use crate::basics::py_sum;
pub use address::*;
pub use admission::{Admission, Admit};
pub use compare::{GraphDifference, StatePart};
pub use dense::DenseRows;
pub use dense_address::DenseBilinear;
pub use graph::*;
pub use lift::*;
pub use linalg::Matrix;
pub use node::*;
pub use ops::*;
pub use region::{Region, Remap};
pub use state::*;
pub use typed_features::LiftTyped;
