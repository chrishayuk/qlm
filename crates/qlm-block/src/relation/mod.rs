//! **The relation read**: which Tokens of its sentence a quantity mention, and a Goal, stand in a role to.
//!
//! An anchor (a mention or a Goal) holds one weighted role edge to each Token its sentence offers. The weights are
//! a fitted log-linear distribution over the path from the anchor to the Token ([`links`]); no word enters them.
//! What a role's words say about a program and its operand slots is counted ([`table`]). Both are estimated
//! together from texts and their answers by expectation maximisation ([`fit`]): the links and the derivation are
//! latent, the programs are executed, and nothing is credited through another component.
//!
//! Given the program and the binding, the anchors' links are independent, so the sum over every link assignment is
//! a product of sums over each anchor's own edges. The edges therefore carry everything the read needs.
//!
//! **What a role is.** The path features are functions of token order. Until a test with changed distances says
//! otherwise, a role is a learned offset template and is not called a holder, a unit or an operator.

pub mod fit;
pub mod graph;
pub mod links;
pub mod operator;
pub mod read;
pub mod table;

pub use fit::{fit_relations, Example, FitBounds, FitReport, Quantity};
pub use graph::{observe, Observed, Words, AFTER, BEFORE};
pub use links::{candidates, Anchor, GoalOrigin, LinkConfig, LinkWeights, Linking, Side};
pub use operator::{Offer, RelationRead, RelationStep, Silent};
pub use read::{answers, links_of, numeral, readings, Reading};
pub use table::{Choice, Link, RelationTable};
