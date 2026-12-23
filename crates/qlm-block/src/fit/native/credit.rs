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

/// Frozen alternatives at one observation. Each has a base log weight
/// and one scalar feature. Offsets and features are never learned here.
pub(in crate::fit) struct Conditional {
    offers: Vec<(f64, f64)>,
    hit: usize,
}

impl Conditional {
    pub(in crate::fit) fn new(offers: impl Iterator<Item = (f64, f64)>, hit: usize) -> Self {
        Self {
            offers: offers.collect(),
            hit,
        }
    }

    /// Mean log probability with the original mass of the addressed set.
    pub(in crate::fit) fn mean(rows: &[Self], beta: f64) -> f64 {
        let mut total = 0.;
        for row in rows {
            total += Self::score(row.offers.iter().copied(), row.hit, beta, true, None);
        }
        total / rows.len() as f64
    }

    /// The same log-linear choice with or without the set's mass.
    /// Optional credit accumulates the local negative log likelihood
    /// gradient. The set mass is frozen so its derivative is zero.
    pub(in crate::fit) fn score(
        offers: impl Iterator<Item = (f64, f64)> + Clone,
        hit: usize,
        beta: f64,
        retain_mass: bool,
        gradient: Option<(f64, &mut f64)>,
    ) -> f64 {
        use crate::cycle::selection::Reduction;
        use qlm_wgraph::linalg::logsumexp;
        let mut scores: Vec<_> = offers.clone().map(|(base, _)| base).collect();
        let Some(&base) = scores.get(hit) else {
            return f64::NAN;
        };
        // Add mass before the evidence, as in the original score. Moving
        // this offset past normalisation changes the last bits of refits.
        let offset = if retain_mass {
            logsumexp(&scores) + base
        } else {
            base
        };
        let mut observed = 0.;
        let terms = offers.clone().enumerate().map(|(i, (_, feature))| {
            if i == hit {
                observed = feature;
            }
            (i, beta * feature)
        });
        Reduction::LogScore
            .accumulate(&mut scores, terms, |_, _| {})
            .expect("same ordered alternatives");
        let z = logsumexp(&scores);
        if let Some((weight, g)) = gradient {
            let mean: f64 = scores
                .iter()
                .zip(offers)
                .map(|(s, (_, x))| (s - z).exp() * x)
                .sum();
            *g += weight * (mean - observed);
        }
        offset + beta * observed - z
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_wgraph::linalg::logsumexp;
    #[test]
    fn both_frozen_offsets_and_local_credit_replay_in_original_order() {
        // Independent pre-consolidation formulae. Match bits, including
        // cases where adding the set mass last would change the answer.
        let mut distinguishes_order = false;
        for n in [1, 2, 3, 9, 47] {
            let base: Vec<_> = (0..n).map(|i| -0.27 - (i * i) as f64 * 0.39).collect();
            let feature: Vec<_> = (0..n).map(|i| -((3 * i + 2) as f64).ln()).collect();
            let offers = base.iter().copied().zip(feature.iter().copied());
            let labels: Vec<_> = (0..n)
                .map(|hit| Conditional::new(offers.clone(), hit))
                .collect();
            for beta in [0., 0.001, 1.3333, 40.] {
                let raw: Vec<_> = offers.clone().map(|(p, x)| p + beta * x).collect();
                let z = logsumexp(&raw);
                let mass = logsumexp(&base);
                let mut total = 0.;
                for hit in 0..n {
                    let share = raw[hit] - z;
                    let original = mass + base[hit] + beta * feature[hit] - z;
                    total += original;
                    distinguishes_order |= original.to_bits() != (mass + share).to_bits();
                    let mut g = -0.2;
                    let observed =
                        Conditional::score(offers.clone(), hit, beta, false, Some((0.37, &mut g)));
                    assert_eq!(observed.to_bits(), share.to_bits());
                    let mean: f64 = raw
                        .iter()
                        .zip(&feature)
                        .map(|(x, f)| (x - z).exp() * f)
                        .sum();
                    assert_eq!(g.to_bits(), (-0.2 + 0.37 * (mean - feature[hit])).to_bits());
                    let got = Conditional::score(offers.clone(), hit, beta, true, None);
                    assert_eq!(got.to_bits(), original.to_bits());
                }
                assert_eq!(
                    Conditional::mean(&labels, beta).to_bits(),
                    (total / n as f64).to_bits()
                );
            }
        }
        assert!(distinguishes_order);
    }

    #[test]
    fn impossible_and_masked_events_never_get_finite_credit() {
        let rows = [(0., -1.), (f64::NEG_INFINITY, 2.)];
        for hit in [1, 2] {
            assert!(!Conditional::score(rows.into_iter(), hit, 0., true, None).is_finite());
        }
    }
}
