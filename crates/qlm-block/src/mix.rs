//! **Mix.** Composition of two next-token distributions over the same outcomes: a base model's
//! log-probabilities and another source's probabilities (e.g. the exact-context memory).
//!
//! Two compositions, each a pure function of its inputs:
//! - **log-linear (geometric):** log q = k_base · log p_base + w · log max(p_other, floor) - log Z.
//!   With k_base = 1 - w it is the weighted geometric mean; with k_base = 1 a product of experts.
//!   The base's contextual ratios survive where the other source is flat.
//! - **linear:** q = (1 - λ) p_base + λ p_other, in the log domain (log-add-exp), with the other
//!   source floored the same way. λ may depend on the context through a [`Gate`].
//!
//! [`Gate`] is a context-dependent weight λ = σ(bias + Σ_i c_i x_i) on caller-supplied features
//! x (e.g. log(1 + count) of a context's evidence in the memory).
//!
//! Reference: `q-lm-arch/v6/ngram.py` (`_MixSession.next_log_probs`: the "loglin" branch and the
//! gated linear branch).

use crate::readout::logsumexp;

fn check(base: &[f64], other: &[f64], floor: f64) -> Result<(), String> {
    if base.len() != other.len() {
        return Err(format!(
            "distributions over {} and {} outcomes",
            base.len(),
            other.len()
        ));
    }
    if base.is_empty() {
        return Err("empty distributions".into());
    }
    if !(floor > 0.0 && floor.is_finite()) {
        return Err(format!("floor {floor} must be finite and > 0"));
    }
    Ok(())
}

/// log q = k_base · base + w · log max(other, floor), normalised (log-probabilities).
pub fn log_linear(
    base_lp: &[f64],
    other_p: &[f64],
    k_base: f64,
    w: f64,
    floor: f64,
) -> Result<Vec<f64>, String> {
    check(base_lp, other_p, floor)?;
    if !(k_base.is_finite() && w.is_finite()) {
        return Err(format!("weights ({k_base}, {w}) must be finite"));
    }
    let mut z: Vec<f64> = base_lp
        .iter()
        .zip(other_p)
        .map(|(&l, &p)| k_base * l + w * p.max(floor).ln())
        .collect();
    let lz = logsumexp(&z);
    if !lz.is_finite() {
        return Err("the log-linear mixture has no mass".into());
    }
    for x in &mut z {
        *x -= lz;
    }
    Ok(z)
}

/// log q = log((1 - lam) exp(base) + lam max(other, floor)), elementwise (log-probabilities;
/// normalised when both inputs are).
pub fn linear(base_lp: &[f64], other_p: &[f64], lam: f64, floor: f64) -> Result<Vec<f64>, String> {
    check(base_lp, other_p, floor)?;
    if !(0.0..=1.0).contains(&lam) {
        return Err(format!("mixture weight {lam} outside [0, 1]"));
    }
    let a0 = (-lam).ln_1p();
    let b0 = lam.ln();
    Ok(base_lp
        .iter()
        .zip(other_p)
        .map(|(&l, &p)| log_add_exp(a0 + l, b0 + p.max(floor).ln()))
        .collect())
}

/// log(e^a + e^b), as numpy's logaddexp.
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == b {
        return a + std::f64::consts::LN_2;
    }
    let m = a.max(b);
    if m == f64::NEG_INFINITY {
        return m;
    }
    m + (-(a - b).abs()).exp().ln_1p()
}

/// A context-dependent mixture weight λ = σ(bias + Σ_i coef_i · x_i).
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub bias: f64,
    pub coef: Vec<f64>,
}

impl Gate {
    /// λ for features x (as many as coefficients).
    pub fn weight(&self, x: &[f64]) -> Result<f64, String> {
        if x.len() != self.coef.len() {
            return Err(format!(
                "{} features for {} coefficients",
                x.len(),
                self.coef.len()
            ));
        }
        let z = self.bias + self.coef.iter().zip(x).map(|(c, v)| c * v).sum::<f64>();
        if !z.is_finite() {
            return Err(format!("gate logit {z} is not finite"));
        }
        Ok(1.0 / (1.0 + (-z).exp()))
    }
}
