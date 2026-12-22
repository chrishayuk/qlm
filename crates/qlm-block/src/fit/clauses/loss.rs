//! The two steps' losses. Both are the negative log probability of what the text shows, among a position's own
//! alternatives: its clause among the earlier clauses, then its word among the words with one source clause.
use crate::cycle::selection::normalise_log;
use crate::fit::native::{
    self,
    credit::{estimate, Conditional, Weighting},
    Estimate, Limits, Progress,
};
use crate::fit::optim::{add, dot};
use rayon::prelude::*;

/// A position whose next word stands in exactly one earlier clause.
pub struct Position {
    pub document: usize,
    /// Its part of the fit's whole weight.
    pub weight: f64,
    /// The evidence of every clause, one after the other.
    pub values: Vec<f64>,
    /// The next word's clause.
    pub clause: usize,
    /// Each member's log probability in the row, and its clause.
    pub members: Vec<(f64, usize)>,
    /// The next word among them.
    pub hit: usize,
}

impl Position {
    /// The log probability of every clause under step 1's weights.
    pub fn clauses(&self, weights: &[f64]) -> Vec<f64> {
        let rows = self.values.chunks_exact(weights.len());
        let mut s: Vec<f64> = rows.map(|v| dot(weights, v)).collect();
        normalise_log(&mut s);
        s
    }

    /// The word's log share of the members' total, given the clauses' log probabilities and step 2's weight.
    pub fn log_share(&self, logp: &[f64], weight: f64) -> f64 {
        Conditional::score(
            self.members.iter().map(|&(base, c)| (base, logp[c])),
            self.hit,
            weight,
            false,
            None,
        )
    }

    fn clause_credit(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let logp = self.clauses(x);
        for (c, v) in self.values.chunks_exact(x.len()).enumerate() {
            let label = f64::from(u8::from(c == self.clause));
            add(g, v, self.weight * (logp[c].exp() - label));
        }
        -self.weight * logp[self.clause]
    }
}

const CHUNK: usize = 1024;

/// Step 1: one weight per type of evidence.
pub fn clause_weights(
    rows: &[Position],
    types: usize,
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<Estimate, native::Refusal> {
    let credit = |i: usize, x: &[f64], g: &mut [f64]| rows[i].clause_credit(x, g);
    estimate(
        rows.len(),
        CHUNK,
        Weighting::Sum(types),
        ridge,
        limits,
        (cancel, report),
        credit,
    )
}

/// Step 2: the weight of the clause's log probability (divided by `scale`), with step 1 frozen at `clause`.
pub fn word_weight(
    rows: &[Position],
    clause: &[f64],
    scale: f64,
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<Estimate, native::Refusal> {
    // Cache only the frozen feature. The offsets already belong to rows.
    let features: Vec<Vec<_>> = rows
        .par_iter()
        .map(|p| {
            let l = p.clauses(clause);
            p.members.iter().map(|m| l[m.1] / scale).collect()
        })
        .collect();
    let credit = |i: usize, x: &[f64], g: &mut [f64]| {
        let p = &rows[i];
        let offers = p.members.iter().zip(&features[i]).map(|(m, &v)| (m.0, v));
        -p.weight * Conditional::score(offers, p.hit, x[0], false, Some((p.weight, &mut g[0])))
    };
    estimate(
        rows.len(),
        CHUNK,
        Weighting::Sum(1),
        ridge,
        limits,
        (cancel, report),
        credit,
    )
}
