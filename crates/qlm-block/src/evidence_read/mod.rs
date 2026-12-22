//! **Provenance-weighted evidence reads over Token nodes** (engine requirement 30; first use: the story memory
//! with origin-dependent trust, DEL3-B step B2).
//!
//! A general element, driven entirely by model data ([`EvidenceParams`]): given the working graph's Token nodes
//! (each a pushed word with its origin as provenance mode) and a state vector, it returns additive evidence over
//! the words, from three reads of earlier Token nodes:
//! - **recency**: once per distinct word, at its latest use inside the window;
//! - **match**: at every use inside the window whose preceding word (and the one before it) matches the current
//!   ones, plus a context term between the preceding word and the current one;
//! - **topic**: decayed sums of the last words' vectors.
//!
//! Evidence from a use is weighted by the **origin** of its Token node: each provenance mode the section accepts
//! has a row of weights per sentence-distance bucket ([`Trust`]); a zero row is equal trust. A mode with no row
//! is refused, never defaulted, and so is a Token with no provenance.
//!
//! Working state: none of its own. Every call reads the Token nodes ([`history`]); nothing about the words is
//! kept outside the graph. Nothing here names a task: the window, the bucket edges, the fades, the end word and
//! the words whose evidence is cleared are section data.
//!
//! The arithmetic and its order follow the frozen contract
//! (`qlm-archive/experiments/gap-002-2026-12-13/handover2/MEMORY-CONTRACT.md`, revision 2), whose reference is
//! numpy in float64. Sums the reference takes with numpy's pairwise reduction use [`qlm_wgraph::linalg::pairwise_sum`]; its
//! matrix products are computed here as plain ordered sums (the reference's are BLAS calls, whose internal order
//! is not specified: the one place a last-bit difference from the reference is possible).

pub(crate) mod compute;
mod history;
pub(crate) use history::observation;
mod operator;
mod params;

pub use compute::{evidence, mix, state};
pub use history::{history, History, Use};
pub use operator::{EvidenceRead, EVIDENCE_READ_SEMANTICS};
pub use params::{EvidenceParams, Trust};
