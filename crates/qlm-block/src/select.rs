//! **Weighted selection.** The one contract for how QLM weighs alternatives: a weight is fixed,
//! counted, or fitted (EM or a convex fit), and alternatives are combined by a linear or a
//! log-linear mixture ([`crate::mix::linear`], [`crate::mix::log_linear`]).
//!
//! The counted estimates every gate uses are here, once:
//! - [`rate`]: a hit rate with a Beta prior, (hits + a) / (n + a + b);
//! - [`backoff`]: a fine estimate shrunk towards a coarser one, (hits + s·prior) / (n + s).
//!
//! Users: the slot read's λ ([`crate::slots::ReadTables::lam`]), the counted gate's fine and
//! coarse λ ([`crate::counted_gate::CountedGate`]), and the numeric stage's END mixture μ.
//! A new gate uses these and the mixtures; it does not add another estimator.
//!
//! The fixed weights the reads share are here, once:
//! - [`Decay`]: the recency decay of an item `age` steps old (slot read, span copy, spelling
//!   copy memory);
//! - [`hop_weight`]: the weight ρ^h of read h of a successive read (slot read, span copy);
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
    order: qlm_wgraph::linalg::Total,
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

/// Primary evidence at one address in immutable model data. A fitted
/// weight replaces the estimate, including a fitted zero of either sign.
pub(crate) struct Observation {
    pub total: f64,
    pub hits: f64,
    pub fitted: Option<f64>,
}

impl Observation {
    pub(crate) fn weight(&self, (a, b): (f64, f64)) -> f64 {
        self.fitted
            .unwrap_or_else(|| rate(self.hits, self.total, a, b))
    }
}

/// The model resolves the observations once. Keys are consecutive rows
/// of equal width, so even wide addresses need no per-row allocation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rates<K> {
    keys: Box<[K]>,
    weights: Box<[f64]>,
    unseen: f64,
}

impl<K: Ord + Copy> Rates<K> {
    pub(crate) fn empty((a, b): (f64, f64)) -> Self {
        Self {
            keys: Box::default(),
            weights: Box::default(),
            unseen: rate(0., 0., a, b),
        }
    }

    pub(crate) fn compile<T: AsRef<[K]>>(
        prior: (f64, f64),
        cells: impl Iterator<Item = (T, Observation)>,
    ) -> Result<Self, String> {
        let mut rows: Vec<_> = cells.map(|(key, o)| (key, o.weight(prior))).collect();
        let Some((first, _)) = rows.first() else {
            return Ok(Self::empty(prior));
        };
        let width = first.as_ref().len();
        if width == 0 || rows.iter().any(|(k, _)| k.as_ref().len() != width) {
            return Err("rate keys need one nonzero width".into());
        }
        rows.sort_unstable_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
        if rows.windows(2).any(|w| w[0].0.as_ref() == w[1].0.as_ref()) {
            return Err("duplicate rate key".into());
        }
        let mut keys = Vec::with_capacity(
            width
                .checked_mul(rows.len())
                .ok_or("rate table too large")?,
        );
        let mut weights = Vec::with_capacity(rows.len());
        for (key, weight) in rows {
            keys.extend_from_slice(key.as_ref());
            weights.push(weight);
        }
        Ok(Self {
            keys: keys.into_boxed_slice(),
            weights: weights.into_boxed_slice(),
            unseen: rate(0., 0., prior.0, prior.1),
        })
    }

    pub(crate) fn load(
        (a, b): (f64, f64),
        width: usize,
        keys: &[K],
        weights: &[f64],
    ) -> Result<Self, String> {
        if width == 0 || width.checked_mul(weights.len()) != Some(keys.len()) {
            return Err("invalid rate table shape".into());
        }
        if !keys.chunks_exact(width).is_sorted_by(|a, b| a < b) {
            return Err("rate keys must be strictly increasing".into());
        }
        Ok(Self {
            keys: keys.into(),
            weights: weights.into(),
            unseen: rate(0., 0., a, b),
        })
    }

    pub(crate) fn rows(&self, width: usize) -> impl ExactSizeIterator<Item = (&[K], f64)> {
        self.keys
            .chunks_exact(width)
            .zip(self.weights.iter().copied())
    }

    pub(crate) fn at(&self, key: Option<&[K]>) -> f64 {
        let Some(key) = key else { return self.unseen };
        let (mut lo, mut hi) = (0, self.weights.len());
        let width = key.len();
        if width.checked_mul(hi) != Some(self.keys.len()) {
            return self.unseen;
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let offset = width * mid;
            match self.keys[offset..offset + width].cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return self.weights[mid],
            }
        }
        self.unseen
    }

    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of_val(&*self.keys) + std::mem::size_of_val(&*self.weights)
    }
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

pub use qlm_wgraph::decay::{finite_nonneg, hop_weight, Decay};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_compile_overrides_and_unseen_weights_before_lookup() {
        let row = |k, total, hits, fitted| {
            (
                k,
                Observation {
                    total,
                    hits,
                    fitted,
                },
            )
        };
        let rates = Rates::compile(
            (1., 4.),
            [
                row(vec![4u64], 7., 4., None),
                row(vec![6], 3., 2., Some(-0.)),
                row(vec![1], 0., 0., None),
                row(vec![2], 0., 0., Some(0.8)),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(rates.bytes(), 64);
        assert_eq!(rates.at(Some(&[6])).to_bits(), (-0_f64).to_bits());
        assert_eq!(rates.at(Some(&[2])), 0.8);
        assert_eq!(rates.at(Some(&[4])), 5. / 12.);
        for key in [&[][..], &[1], &[3], &[2, 4]] {
            assert_eq!(rates.at(Some(key)), 1. / 5.);
        }
        assert_eq!(rates.at(None), 1. / 5.);
        assert_eq!(Rates::<u64>::empty((1., 4.)).at(Some(&[0])), 1. / 5.);
        for second in [vec![1], vec![1, 2], vec![]] {
            assert!(Rates::compile(
                (1., 4.),
                [row(vec![1], 1., 0., None), row(second, 1., 0., None)].into_iter()
            )
            .is_err());
        }
    }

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
        for d in [
            Decay::Off,
            Decay::PerStep(0.5),
            Decay::HalfLife(3.0),
            Decay::LogRate(0.7),
        ] {
            assert_eq!(d.check(), Ok(()));
            assert_eq!(d.weight(0), 1.0);
            assert_eq!(d.log_weight(0), 0.0);
            // weight and log-weight agree; weights do not increase with age (base <= 1)
            for age in 1..20u64 {
                assert!((d.weight(age).ln() - d.log_weight(age)).abs() < 1e-12);
                assert!(d.weight(age) <= d.weight(age - 1));
            }
        }
        assert_eq!(Decay::Off.weight(1 << 40), 1.0);
        assert_eq!(Decay::PerStep(0.5).weight(3), 0.125);
        assert_eq!(Decay::PerStep(1.0).weight(1000), 1.0);
        assert_eq!(Decay::HalfLife(2.0).weight(4), 0.25);
        assert_eq!(Decay::HalfLife(f64::INFINITY).weight(1 << 40), 1.0);
        assert_eq!(Decay::LogRate(0.0).log_weight(5), 0.0);
        assert_eq!(Decay::LogRate(0.5).log_weight(3), -1.5);
        // a very old item underflows to weight 0, never NaN
        assert_eq!(Decay::PerStep(0.5).weight(u64::MAX), 0.0);
        assert_eq!(Decay::HalfLife(1.0).weight(u64::MAX), 0.0);
        assert_eq!(Decay::LogRate(1.0).weight(u64::MAX), 0.0);
    }

    #[test]
    fn decay_is_computed_as_the_stages_computed_it() {
        // the stages' own expressions, bit for bit
        for &(x, age) in &[(0.3, 7u64), (0.9, 1), (0.123456789, 1234), (2.5, 3)] {
            assert_eq!(Decay::PerStep(x).weight(age), x.powf(age as f64));
            assert_eq!(Decay::HalfLife(x).weight(age), 2f64.powf(-(age as f64) / x));
            let m = 1.7;
            assert_eq!(m + Decay::LogRate(x).log_weight(age), m - x * age as f64);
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
            Decay::LogRate(-0.1),
            Decay::LogRate(f64::INFINITY),
            Decay::LogRate(f64::NAN),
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
