//! The two steps' losses. Both are the negative log probability of what the text shows, among a position's own
//! alternatives: its clause among the earlier clauses, then its word among the words with one source clause.
use super::super::native::{self, minimize, Estimate, Limits, Progress};
use qlm_wgraph::linalg::logsumexp;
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add(g: &mut [f64], values: &[f64], by: f64) {
    g.iter_mut().zip(values).for_each(|(g, v)| *g += by * v);
}

impl Position {
    /// The log probability of every clause under step 1's weights.
    pub fn clauses(&self, weights: &[f64]) -> Vec<f64> {
        let rows = self.values.chunks_exact(weights.len());
        let mut s: Vec<f64> = rows.map(|v| dot(weights, v)).collect();
        let z = logsumexp(&s);
        s.iter_mut().for_each(|x| *x -= z);
        s
    }

    /// The word's log share of the members' total, given the clauses' log probabilities and step 2's weight.
    pub fn log_share(&self, logp: &[f64], weight: f64) -> f64 {
        let s: Vec<f64> = (self.members.iter())
            .map(|&(base, c)| base + weight * logp[c])
            .collect();
        s[self.hit] - logsumexp(&s)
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

/// The weights that minimise the sum of `credit` over `0..positions` plus `ridge` times their squared length.
/// `credit` returns a position's loss and adds its gradient.
///
/// TEMPORARY (owner: the clause experiment): the loop of [`crate::fit::reuse::weights`] with a weight per position.
/// Exit: the engine's shared form of that loop is on this branch; then this one is deleted.
fn solve(
    positions: usize,
    types: usize,
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
    credit: impl Fn(usize, &[f64], &mut [f64]) -> f64 + Sync,
) -> Result<Estimate, native::Refusal> {
    if positions == 0 {
        return Err(native::Refusal::Empty);
    }
    let starts: Vec<usize> = (0..positions).step_by(CHUNK).collect();
    let objective = |x: &[f64]| {
        // fixed chunks reduced in order: the result does not depend on the threads
        let parts: Vec<(f64, Vec<f64>)> = (starts.par_iter())
            .map(|&from| {
                let mut g = vec![0.0; types];
                let to = (from + CHUNK).min(positions);
                let loss = (from..to).map(|i| credit(i, x, &mut g)).sum();
                (loss, g)
            })
            .collect();
        let (mut loss, mut g) = (ridge * dot(x, x), vec![0.0; types]);
        for (l, part) in parts {
            loss += l;
            add(&mut g, &part, 1.0);
        }
        add(&mut g, x, 2.0 * ridge);
        Ok((loss, g))
    };
    minimize(
        vec![0.0; types],
        limits,
        positions,
        cancel,
        report,
        objective,
    )
}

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
    solve(rows.len(), types, ridge, limits, cancel, report, credit)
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
    let logp = |p: &Position| -> Vec<f64> {
        let l = p.clauses(clause);
        p.members.iter().map(|m| l[m.1] / scale).collect()
    };
    let logp: Vec<Vec<f64>> = rows.par_iter().map(logp).collect();
    let credit = |i: usize, x: &[f64], g: &mut [f64]| {
        let (p, l) = (&rows[i], &logp[i]);
        let s: Vec<f64> = (p.members.iter().zip(l))
            .map(|(m, l)| m.0 + x[0] * l)
            .collect();
        let z = logsumexp(&s);
        let mean: f64 = s.iter().zip(l).map(|(s, l)| (s - z).exp() * l).sum();
        g[0] += p.weight * (mean - l[p.hit]);
        -p.weight * (s[p.hit] - z)
    };
    solve(rows.len(), 1, ridge, limits, cancel, report, credit)
}
