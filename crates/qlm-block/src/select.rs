//! **Weighted selection.** The one contract for how QLM weighs alternatives: a weight is fixed,
//! counted, or fitted (EM or a convex fit), and alternatives are combined by a linear or a
//! log-linear mixture ([`crate::mix::linear`], [`crate::mix::log_linear`]).
//!
//! The counted estimates every gate uses are here, once:
//! - [`rate`]: a hit rate with a Beta prior, (hits + a) / (n + a + b);
//! - [`backoff`]: a fine estimate shrunk towards a coarser one, (hits + s·prior) / (n + s).
//!
//! A new gate uses these and the mixtures; it does not add another estimator.
//!
//! The fixed weights the reads share are here, once:
//! - [`Decay`]: the recency decay of an item `age` steps old (the copy and evidence reads);
//! - [`hop_weight`]: the weight ρ^h of read h of a successive read;
//! - [`finite_nonneg`]: the check of a non-negative weight parameter.

mod features;
pub(crate) use features::FeatureCounts;

/// Resolve a categorical observation once in model order. Omitted
/// outcomes retain the additive prior. An explicit zero row is still
/// observable to the caller, even if no probability can be assigned.
pub(crate) fn smoothed_outcomes(
    width: usize,
    prior: f64,
    counts: impl Iterator<Item = (usize, f64)>,
    order: crate::maths::Total,
) -> Result<Option<Vec<f64>>, String> {
    finite_nonneg(prior, "smoothing")?;
    let mut row = vec![prior; width];
    for (index, count) in counts {
        finite_nonneg(count, "outcome count")?;
        *row.get_mut(index).ok_or("outcome outside support")? += count;
    }
    let z = order.sum(&row);
    if !z.is_finite() {
        return Err("nonfinite outcome mass".into());
    }
    if z == 0. {
        return Ok(None);
    }
    for x in &mut row {
        *x /= z;
    }
    Ok(Some(row))
}

/// (hits + a) / (n + a + b).
#[inline]
pub fn rate(hits: f64, n: f64, a: f64, b: f64) -> f64 {
    (hits + a) / (n + a + b)
}

/// (hits + s·prior) / (n + s).
#[inline]
pub fn backoff(hits: f64, n: f64, s: f64, prior: f64) -> f64 {
    (hits + s * prior) / (n + s)
}

/// Logistic weight of a binary choice. Centre and scale in feature order
/// before the dot product. Clipping applies after the intercept.
pub(crate) fn logistic(
    features: &[f64],
    bias: f64,
    coefficients: &[f64],
    standardise: Option<(&[f64], &[f64])>,
    clip: Option<f64>,
) -> Result<f64, String> {
    if features.len() != coefficients.len() {
        return Err(format!(
            "{} features for {} coefficients",
            features.len(),
            coefficients.len()
        ));
    }
    if standardise.is_some_and(|(m, s)| m.len() != features.len() || s.len() != features.len()) {
        return Err("gate standardisation width differs from feature count".into());
    }
    if clip.is_some_and(|b| b.is_nan() || b < 0.) {
        return Err("invalid gate logit bound".into());
    }
    let mut sum = 0.;
    for (i, (&x, &coefficient)) in features.iter().zip(coefficients).enumerate() {
        let x = standardise.map_or(x, |(mean, scale)| (x - mean[i]) / scale[i]);
        sum += x * coefficient;
    }
    let mut z = bias + sum;
    if let Some(bound) = clip {
        z = z.clamp(-bound, bound);
    }
    if !z.is_finite() {
        return Err(format!("gate logit {z} is not finite"));
    }
    Ok(1.0 / (1.0 + (-z).exp()))
}

mod decay;
pub use decay::{finite_nonneg, hop_weight, Decay};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logistic_arithmetic_and_limits() {
        let xs = [0.7_f64, -0.3];
        let coef = [2., 4.];
        let norm = Some((&[0.5, 0.1][..], &[0.3, 0.4][..]));
        for b in [-100., 0., 100.] {
            let dot = (xs[0] - 0.5) / 0.3 * 2. + (xs[1] - 0.1) / 0.4 * 4.;
            let z = (b + dot).clamp(-5., 5.);
            assert_eq!(
                logistic(&xs, b, &coef, norm, Some(5.)).unwrap(),
                1. / (1. + (-z).exp())
            );
            let simple = b + (2. * xs[0] + 4. * xs[1]);
            assert_eq!(
                logistic(&xs, b, &coef, None, None).unwrap(),
                1. / (1. + (-simple).exp())
            );
        }
        assert!(logistic(&xs, 0., &[], None, None).is_err());
        assert!(logistic(&xs, 0., &coef, Some((&[], &[])), None).is_err());
        assert!(logistic(&xs, 0., &coef, None, Some(f64::NAN)).is_err());
        assert!(logistic(&xs, f64::NAN, &coef, None, None).is_err());
    }

    #[test]
    fn estimates() {
        assert_eq!(rate(0.0, 0.0, 1.0, 3.0), 0.25);
        assert_eq!(rate(3.0, 4.0, 1.0, 1.0), 4.0 / 6.0);
        assert_eq!(backoff(0.0, 0.0, 2.0, 0.3), 0.3);
        assert_eq!(backoff(5.0, 10.0, 0.0, 0.3), 0.5);
    }

    #[test]
    fn decay_contract() {
        // age 0 has weight 1 (log-weight 0) under every decay
        for d in [Decay::Off, Decay::PerStep(0.5), Decay::HalfLife(3.0)] {
            assert_eq!(d.check(), Ok(()));
            assert_eq!(d.weight(0), 1.0);
            // weights do not increase with age (base <= 1)
            for age in 1..20u64 {
                assert!(d.weight(age) <= d.weight(age - 1));
            }
        }
        assert_eq!(Decay::Off.weight(1 << 40), 1.0);
        assert_eq!(Decay::PerStep(0.5).weight(3), 0.125);
        assert_eq!(Decay::PerStep(1.0).weight(1000), 1.0);
        assert_eq!(Decay::HalfLife(2.0).weight(4), 0.25);
        assert_eq!(Decay::HalfLife(f64::INFINITY).weight(1 << 40), 1.0);
        // a very old item underflows to weight 0, never NaN
        assert_eq!(Decay::PerStep(0.5).weight(u64::MAX), 0.0);
        assert_eq!(Decay::HalfLife(1.0).weight(u64::MAX), 0.0);
    }

    #[test]
    fn decay_is_computed_as_the_stages_computed_it() {
        // the stages' own expressions, bit for bit
        for &(x, age) in &[(0.3, 7u64), (0.9, 1), (0.123456789, 1234), (2.5, 3)] {
            assert_eq!(Decay::PerStep(x).weight(age), x.powf(age as f64));
            assert_eq!(Decay::HalfLife(x).weight(age), 2f64.powf(-(age as f64) / x));
        }
    }

    #[test]
    fn decay_refuses_parameters_outside_its_domain() {
        for d in [
            Decay::PerStep(0.0),
            Decay::PerStep(-0.5),
            Decay::PerStep(f64::INFINITY),
            Decay::PerStep(f64::NAN),
            Decay::HalfLife(0.0),
            Decay::HalfLife(-1.0),
            Decay::HalfLife(f64::NAN),
        ] {
            assert!(d.check().is_err(), "{d:?}");
        }
    }

    #[test]
    fn hop_weights() {
        for rho in [0.0, 0.25, 0.5, 1.0, 0.1234567890123, 3.0] {
            assert_eq!(hop_weight(rho, 0), 1.0);
            // the second read's weight is rho itself, exactly
            assert_eq!(hop_weight(rho, 1), rho);
        }
        assert_eq!(hop_weight(0.5, 3), 0.125);
        assert_eq!(hop_weight(0.0, 2), 0.0);
        let mut x = 0.0f64;
        for _ in 0..10_000 {
            x = (x + 0.618_033_988_749_895) % 1.0;
            assert_eq!(hop_weight(x, 1), x);
        }
    }

    #[test]
    fn non_negative_parameters() {
        assert_eq!(finite_nonneg(0.0, "rho"), Ok(()));
        assert_eq!(finite_nonneg(2.5, "rho"), Ok(()));
        assert_eq!(
            finite_nonneg(-1.0, "rho"),
            Err("rho -1 must be finite and >= 0".into())
        );
        assert!(finite_nonneg(f64::NAN, "recency").is_err());
        assert!(finite_nonneg(f64::INFINITY, "recency").is_err());
    }
}
