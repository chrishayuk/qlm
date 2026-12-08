//! **Capability addressing over the working graph** (C1, the step after checkpoint-resident capabilities): which
//! Capability node the next step calls is a read of the graph, not a caller's score vector.
//!
//! - **Candidates** are the Capability nodes a composed session (or [`ModelLibrary::write_nodes`]) wrote, each
//!   resolved to its operation through the model's library ([`capability_candidates`]); a node the library does not
//!   hold is refused, a node whose program the invoke step cannot call is named in `not_callable`.
//! - **Features** are read from the graph and the derivation, in named families ([`FAMILIES`], data): the inputs'
//!   count and relations, the constants' count, the typed state ([`crate::invoke::state_features_of`]), the goal's
//!   declared type (an allow-list, [`GOAL_ATTRIBUTES`]), and the partial derivation (depth, previous op, what it read, its Result's relations). Index-free
//!   and value-free.
//! - **The scorer** ([`CapabilityAddress`]) is a counted table P(capability | features), class A: fitted by
//!   [`fit_capability_address`] from execution records ([`CapabilityRecord`]: the features at a step and the
//!   capability a successful derivation used there), collected from the cycle's own Accepted chains
//!   ([`records_from_chain`]) or supplied. Smoothing is explicit; fitting is deterministic; the table is
//!   content-addressed ([`CapabilityAddress::content_id`]) and has a checked JSON form.
//! - **Selection** is the cycle's: the scores enter [`crate::cycle::InvokeTransform`] (through
//!   [`CapabilityAddress::cycle_scorer`]) or [`crate::invoke::invoke_step`] (through
//!   [`CapabilityAddress::score_graph`]), which keep the `top_caps` best and weight the candidates by them. The
//!   caller-vector path is unchanged.
//! - **As an `Address`**: [`CapabilityNodes`] scores the graph's Capability nodes from a query node (the goal).
//!
//! No gold answer is read at inference: the records come from training derivations.

mod features;
mod nodes;
mod table;

#[cfg(doc)]
use crate::model_library::ModelLibrary;

pub use features::{
    capability_features, check_families, feature_in_families, StateView, FAMILIES, GOAL_ATTRIBUTES,
    INPUT_FAMILIES,
};
pub use nodes::{
    capability_candidates, records_from_chain, records_from_steps, CapabilityCandidates,
    CapabilityNodes,
};
pub use table::{fit_capability_address, CapabilityAddress, CapabilityRecord, SEMANTICS};

/// Every family, as owned names (the default a caller fits with).
pub fn all_families() -> Vec<String> {
    FAMILIES.iter().map(|f| f.to_string()).collect()
}
