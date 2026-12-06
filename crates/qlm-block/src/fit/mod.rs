//! **Learning.** Procedures that fit one part of the block while the rest is frozen. The
//! inference model (the stage modules and [`crate::model::Model`]) does not depend on them.
//!
//! - [`attention`]: the attention step's forward pass and parameter gradient (local credit
//!   through a frozen readout), streamed, for the research layer's optimiser; the read's value
//!   is the embedding or a separate value table (e.g. embedding + attended role);
//! - [`values`]: value representations by walking the read graph (routes, addressing and
//!   readout frozen): the convex objective, row and joint optimisers;
//! - [`hmm`]: Baum-Welch for the HMM of contextual roles ([`crate::hmm::Hmm`]).
//!
//! The readout's objective lives with its forward pass, in [`crate::readout::linear`].

pub mod attention;
pub mod hmm;
pub mod plan;
pub mod reads;
pub mod values;
