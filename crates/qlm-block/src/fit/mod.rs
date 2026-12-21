//! **Learning.** Procedures that fit one part of the block while the rest is frozen. The
//! inference model (the stage modules and [`crate::model::Model`]) does not depend on them.
//!
//! - [`attention`]: the attention step's forward pass and parameter gradient (local credit
//!   through a frozen readout), streamed, for the research layer's optimiser; the read's value
//!   is the embedding or a separate value table (e.g. embedding + attended role);
//! - [`values`]: value representations by walking the read graph (routes, addressing and
//!   readout frozen): the convex objective, row and joint optimisers;
//! - [`interact`]: the interaction block's outputs and credit ([`crate::interact`]), for its own
//!   matrices and for the state it reads (so an upstream read can be fitted with it downstream);
//! - [`story_read`]: the story read's reads over a corpus of stories and its credit
//!   ([`crate::story::StoryRead`]: value table and addressing);
//! - [`embed`]: static word embeddings from corpus statistics (PPMI over positional contexts, truncated SVD);
//! - [`word_associations`]: which words the stories of a text hold together, against chance, smoothed towards
//!   [`word_classes`] (k-means over the embedding's rows);
//! - [`hmm`]: Baum-Welch for the HMM of contextual roles ([`crate::hmm::Hmm`]).
//!
//! The readout's objective lives with its forward pass, in [`crate::readout::linear`].

pub mod attention;
pub mod clauses;
pub mod embed;
pub mod frozen;
pub mod hmm;
pub mod interact;
pub mod new_words;
mod optim;
pub mod plan;
pub mod reads;
pub mod relevance;
pub mod reuse;
pub mod story_read;
pub mod values;
pub mod word_associations;
pub mod word_classes;

pub mod base;
pub mod corpus;
pub mod native;
pub mod occurrence;
