//! **A gated copy read over Token nodes** (engine requirement 28; first use: learned copying, DEL3-B step B2).
//! The second operator on the read of earlier Token nodes that [`crate::evidence_read`] introduced.
//!
//! A general element, driven entirely by model data ([`CopyParams`]). At a word start, with t the last word:
//! - **candidates** are the earlier places j (1 ≤ j < t) whose follower j + 1 may be copied: not the unknown word,
//!   and of an origin the section lists ([`CopyParams::sources`]);
//! - **address**: each place has an address row q_j = [z_j, z_(j-1)] · L with z = (state − mean) · projection;
//!   the weights are a softmax of −|q_j − q_t|²;
//! - **copy distribution**: each weight goes to the word that followed its place;
//! - **gate**: a logistic on standardised features (best score, log of the largest copy mass, entropy of an
//!   evidence distribution, weight on places whose last two words are the present two by lexical form, [`crate::lexical`]:
//!   a word without one matches nothing and is reported; the running evidences);
//!   above the threshold the output is (1 − g) p + g d, otherwise the input row, bit for bit;
//! - **running evidence**: after the word is known, each rate's evidence becomes rate · e + δ, with δ the clipped
//!   log ratio of the copy mass of that word to its evidence probability.
//!
//! Working state: none of its own. The words and origins are the graph's Token nodes ([`crate::evidence_read::history`]);
//! the address rows and the running evidences live on Token nodes (written by the operator's settlement).
//! Nothing here names a task: the unknown word, the origins, the rates, clips, floors and threshold are section data.
//!
//! The arithmetic and its order follow delivery's frozen contract
//! (`qlm-archive/experiments/delivery-2026-12-12/del3/copy/ENGINE-CONTRACT.md`, revision 2; reference `copyrev2rt.py`,
//! numpy in float64). Sums the reference takes with numpy's pairwise reduction use
//! [`qlm_wgraph::linalg::pairwise_sum`]; its matrix products are plain ordered sums here.

pub(crate) mod compute;
mod operator;
mod params;
mod places;

pub use compute::{address, mix, project, settle, Reading};
pub use operator::{CopyRead, COPY_READ_SEMANTICS};
pub use params::{CopyParams, FITTED_BEFORE_RECORDED, FIXED_FEATURES};

#[cfg(test)]
mod identity_tests;
