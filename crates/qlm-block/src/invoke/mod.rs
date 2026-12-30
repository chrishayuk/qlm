//! **Invoking capabilities over the working graph** (graph-native convergence, window 2.4): the
//! cycle Address → Read → Transform → Write → Re-address for acquired capabilities.
//!
//! - **Address** ([`CountedKeys`]): capabilities are proposed from features of the working graph
//!   (the caller's lexical features of the goal, and [`state_features`] of the typed state) by
//!   counted naive Bayes, a model-graph table estimated by counting; then filtered by what the
//!   state admits: arity (enough operands), declared domain, and definedness (the program executes
//!   within its bound). No gold answer is consulted.
//! - **Read / bind** ([`BindTable`]): a proposed capability's inputs are bound to operand nodes
//!   (Quantity and Result nodes with an exact value, and caller-declared constants, [`write_constant`]) by
//!   counted P(features of the operand | capability, slot). [`Bindings`] says whether one operand may fill
//!   several slots (`square = multiply(x, x)`).
//! - **Transform**: the capability runs exactly by [`qlm_program::exec`] under stated bounds.
//! - **Write**: an applied candidate becomes a Result node (value, `derived_from` edges to the
//!   bound nodes in slot order, provenance Acquired with the capability's content id); a later step of the
//!   derivation reads it as an operand (re-address).
//!
//! The steps run in the bounded cycle ([`crate::cycle::InvokeTransform`]). Every bound is the caller's
//! ([`crate::cycle::InvokeBounds`]); every learned table is data with counts.

mod bind;
mod constant;
pub(crate) mod enumerate;
mod identity;
pub(crate) use identity::{CHECKED, PRODUCER};
mod keys;
mod step;
pub(crate) use step::{feature_operands, operand_nodes, CheckedOffer};

pub use bind::BindTable;
pub use constant::{is_constant, write_constant, CONSTANT};
pub use keys::CountedKeys;
pub use step::{
    operands, state_features, state_features_of, Applied, Bindings, Classified, Invocable, Operand,
};

pub mod scoped;
