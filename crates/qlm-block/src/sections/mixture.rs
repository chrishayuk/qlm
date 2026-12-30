//! How the exact memory composes with the model, and the log-linear mask terms.
use crate::mix::{ExactMix, MaskTerm};

/// The exact memory's composition (with an exact memory) and the mask terms.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixture {
    pub exact: Option<ExactMix>,
    pub mask_terms: Vec<MaskTerm>,
}
