//! Q-LM statistical learning.
//!
//! `hmm`: contextual roles (QLM-BLOCK-001 S1). Each token's role is the forward posterior
//! over K hidden states given its sentence so far. Learned by Baum-Welch: EM by expected
//! counts, no gradient. The reference is `q-lm/v5/hmm.py`. The Python version uses numpy's
//! matrix products, whose summation order is BLAS's, so parity is to a tolerance (1e-12
//! relative), not bit-identity.

pub mod hmm;
