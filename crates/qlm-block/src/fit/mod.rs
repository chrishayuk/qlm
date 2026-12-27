//! **Learning.** Procedures that fit one part of the block while the rest is frozen. The
//! inference model (the stage modules and [`crate::model::Model`]) does not depend on them.
//!
//! - [`embed`]: static word embeddings from corpus statistics (PPMI over positional contexts, truncated SVD);
//! - [`relevance`]: the relevance matrices of the attention step;
//! - [`base`] and [`native`]: the base model with an exact memory, as `qlm fit` runs it;
//! - [`occurrence`], [`reuse`], [`clauses`] and [`selected`]: the acquired reads, as `qlm acquire` runs them;
//! - [`programs`]: the weights that mix a program read's supplied members, by EM.
//!
//! The readout's objective lives with its forward pass, in [`crate::readout::linear`].

pub mod clauses;
pub mod embed;
mod optim;
pub mod relevance;
pub mod reuse;
pub mod selected;

pub mod base;
pub mod corpus;
pub mod native;
pub mod occurrence;
pub mod programs;
pub mod request_json;
