//! Ordered local losses with fixed chunk boundaries. Keep the declared
//! averaging and ridge order so parallel reductions replay bit for bit.
use super::{minimize, Estimate, Limits, Progress, Refusal};
use crate::fit::optim::{add, dot};
use rayon::prelude::*;

pub(in crate::fit) enum Weighting<'a> {
    Sum(usize),
    Mean(&'a [bool]),
}

pub(in crate::fit) fn estimate(
    positions: usize,
    chunk: usize,
    weighting: Weighting<'_>,
    ridge: f64,
    limits: Limits,
    callbacks: (&dyn Fn() -> bool, &dyn Fn(Progress)),
    credit: impl Fn(usize, &[f64], &mut [f64]) -> f64 + Sync,
) -> Result<Estimate, Refusal> {
    if positions == 0 {
        return Err(Refusal::Empty);
    }
    if chunk == 0 {
        return Err(Refusal::InvalidSettings);
    }
    let width = match weighting {
        Weighting::Sum(n) => n,
        Weighting::Mean(mask) => mask.len(),
    };
    let zeros = || vec![0.; width];
    let objective = |x: &[f64]| {
        let parts: Vec<(f64, Vec<f64>)> = (0..positions.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let mut g = zeros();
                let first = block * chunk;
                let end = first.saturating_add(chunk).min(positions);
                let loss = (first..end).map(|i| credit(i, x, &mut g)).sum();
                (loss, g)
            })
            .collect();
        let penalty = ridge * dot(x, x);
        let mut loss = match weighting {
            Weighting::Sum(_) => penalty,
            Weighting::Mean(_) => 0.,
        };
        let mut g = zeros();
        for (l, part) in parts {
            loss += l;
            add(&mut g, &part, 1.);
        }
        match weighting {
            Weighting::Sum(_) => add(&mut g, x, 2. * ridge),
            Weighting::Mean(mask) => {
                let n = positions as f64;
                loss = loss / n + penalty;
                for ((g, x), used) in g.iter_mut().zip(x).zip(mask) {
                    *g = if *used { *g / n + 2. * ridge * x } else { 0. };
                }
            }
        }
        Ok((loss, g))
    };
    minimize(
        zeros(),
        limits,
        positions,
        callbacks.0,
        callbacks.1,
        objective,
    )
}
