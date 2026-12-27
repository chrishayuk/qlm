//! The mixing of the members' decisions with the row below, given the weights. Nothing here runs a program or fits a
//! weight.
//!
//! The row is `(1 - lambda S) base + lambda sum_i pi_i [w = d_i]`, the sum over the members that decided, with `S` the
//! sum of their shares `pi_i`. An abstaining member's share stays with the row below. Two members that decide one word
//! add their shares for it before the proposal is made: the shared selection admits each outcome once.
use super::Weights;
use crate::cycle::selection::Empty;
use crate::cycle::{Opens, Selection};
use crate::mix::Floor;
use crate::occurrence::ReadError;

/// A mixed row and the shares that made it.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixed {
    pub row: Vec<f64>,
    /// The sum of the shares of the members that decided.
    pub decided: f64,
    /// Each decided word with the summed share of the members that decided it, in the order of the first member that
    /// decided it.
    pub shares: Vec<(u32, f64)>,
}

/// The decided words, summed by word in member order. Each member's own share is `weights.shares[i]`.
pub fn summed(weights: &Weights, decided: &[Option<u32>]) -> Vec<(u32, f64)> {
    let mut shares: Vec<(u32, f64)> = Vec::new();
    for (word, &share) in decided.iter().zip(&weights.shares) {
        let Some(word) = *word else { continue };
        match shares.iter_mut().find(|(w, _)| *w == word) {
            Some((_, s)) => *s += share,
            None => shares.push((word, share)),
        }
    }
    shares
}

/// The row of one position: the base row, with `decided[i]` the row the `i`th member decided, if it did.
pub fn mix(weights: &Weights, decided: &[Option<u32>], base: &[f64]) -> Result<Mixed, ReadError> {
    if decided.len() != weights.shares.len() {
        return Err("program read members".into());
    }
    let shares = summed(weights, decided);
    let total: f64 = shares.iter().map(|(_, s)| s).sum();
    let selection = Selection {
        opens: Opens::Always,
        floor: Floor::None,
        empty: Empty::Skip,
    };
    if total <= 0.0 {
        // every member abstained, or every one that decided has no share: the row below, untouched
        return Ok(Mixed {
            row: base.to_vec(),
            decided: total,
            shares,
        });
    }
    let terms = shares.iter().map(|&(w, s)| (w, s / total));
    let proposal = crate::copy_read::compute::copy_proposal(weights.lambda * total, terms)
        .map_err(ReadError::Selection)?;
    let row = selection
        .apply(base, Some(&proposal))
        .map_err(ReadError::Selection)?;
    Ok(Mixed {
        row,
        decided: total,
        shares,
    })
}

/// The probability of `target` under the mixture, from the base row's probability of it alone. The fit's form of
/// [`mix`], tested against it.
pub fn probability(weights: &Weights, decided: &[Option<bool>], base: f64) -> f64 {
    let (mut total, mut hit) = (0.0, 0.0);
    for (d, &share) in decided.iter().zip(&weights.shares) {
        if let Some(h) = d {
            total += share;
            hit += if *h { share } else { 0.0 };
        }
    }
    (1.0 - weights.lambda * total) * base + weights.lambda * hit
}
