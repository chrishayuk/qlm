//! The working graph: Token occurrences in text order, and the typed nodes, exact attributes, relations and dense
//! rows written around them. Knotrail holds the relations, attributes and indexes.

pub mod address;
pub mod admission;
pub mod basics;
pub mod compare;
pub mod decay;
pub mod decoder;
pub mod dense;
pub mod dense_address;
pub mod descent;
pub mod factorise;
pub mod graph;
type Incoming = knotrail::linked::Incoming<basics::TypeId, basics::NodeId>;
pub mod linalg;
pub mod node;
pub mod occurrence;
pub mod path;
pub mod policies;
pub mod region;
pub mod sequence;
pub mod state;

pub use address::*;
pub use admission::{Admission, Admit};
pub use compare::{GraphDifference, StatePart};
pub use dense::DenseRows;
pub use dense_address::DenseBilinear;
pub use graph::*;
pub use linalg::Matrix;
pub use node::*;
pub use region::{Region, Remap};
pub use state::*;
