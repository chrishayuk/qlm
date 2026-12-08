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

/// How a mixture weight is obtained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weight {
    /// Supplied, or fitted elsewhere (by EM or a convex fit) and stored.
    Fixed(f64),
    /// A counted hit rate with a Beta(a, b) prior.
    Counted { hits: f64, n: f64, a: f64, b: f64 },
}

impl Weight {
    pub fn value(self) -> f64 {
        match self {
            Weight::Fixed(w) => w,
            Weight::Counted { hits, n, a, b } => rate(hits, n, a, b),
        }
    }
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

/// A recency decay: the weight of an item `age` steps old, one exponential decay in the age.
/// The variants are the parametrisations the stages were fitted with. Each is computed exactly
/// as its stage computes it (they are not converted into one another, which would move results
/// by rounding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decay {
    /// No decay: weight 1 at every age.
    Off,
    /// Weight `base^age` (`base` finite and > 0). The slot read.
    PerStep(f64),
    /// Weight `2^(-age / half)` (`half` > 0, possibly infinite). The spelling copy memory.
    HalfLife(f64),
    /// Log-weight `-rate · age` (`rate` finite and >= 0), added to a score before its softmax.
    /// The span copy's match penalty.
    LogRate(f64),
}

impl Decay {
    /// Whether the parameter is in its variant's domain.
    pub fn check(&self) -> Result<(), String> {
        match *self {
            Decay::Off => Ok(()),
            Decay::PerStep(b) if b > 0.0 && b.is_finite() => Ok(()),
            Decay::PerStep(b) => Err(format!("decay base {b} must be finite and > 0")),
            Decay::HalfLife(h) if h > 0.0 => Ok(()),
            Decay::HalfLife(h) => Err(format!("half-life {h} must be > 0")),
            Decay::LogRate(r) => finite_nonneg(r, "decay rate"),
        }
    }

    /// The weight at `age`.
    #[inline]
    pub fn weight(&self, age: u64) -> f64 {
        match *self {
            Decay::Off => 1.0,
            Decay::PerStep(b) => b.powf(age as f64),
            Decay::HalfLife(h) => 2f64.powf(-(age as f64) / h),
            Decay::LogRate(r) => (-(r * age as f64)).exp(),
        }
    }

    /// The log-weight at `age` (the natural log of [`Decay::weight`], up to rounding; exact
    /// for [`Decay::Off`] and [`Decay::LogRate`]).
    #[inline]
    pub fn log_weight(&self, age: u64) -> f64 {
        match *self {
            Decay::Off => 0.0,
            Decay::PerStep(b) => age as f64 * b.ln(),
            Decay::HalfLife(h) => -(age as f64) / h * std::f64::consts::LN_2,
            Decay::LogRate(r) => -(r * age as f64),
        }
    }
}

/// The weight of read `hop` of a successive read: `rho^hop` (1 for the first read, `rho` for
/// the second). `rho` is finite and >= 0 ([`finite_nonneg`]).
#[inline]
pub fn hop_weight(rho: f64, hop: usize) -> f64 {
    rho.powf(hop as f64)
}

/// `x` is a finite, non-negative weight parameter named `what`.
pub fn finite_nonneg(x: f64, what: &str) -> Result<(), String> {
    if x >= 0.0 && x.is_finite() {
        Ok(())
    } else {
        Err(format!("{what} {x} must be finite and >= 0"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates() {
        assert_eq!(rate(0.0, 0.0, 1.0, 3.0), 0.25);
        assert_eq!(rate(3.0, 4.0, 1.0, 1.0), 4.0 / 6.0);
        assert_eq!(backoff(0.0, 0.0, 2.0, 0.3), 0.3);
        assert_eq!(backoff(5.0, 10.0, 0.0, 0.3), 0.5);
        assert_eq!(Weight::Fixed(0.7).value(), 0.7);
        assert_eq!(
            Weight::Counted {
                hits: 1.0,
                n: 2.0,
                a: 1.0,
                b: 1.0
            }
            .value(),
            0.5
        );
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
