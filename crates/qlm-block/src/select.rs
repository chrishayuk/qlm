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

pub use qlm_wgraph::decay::{finite_nonneg, hop_weight, Decay};

#[cfg(test)]
mod tests {
    use super::*;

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
