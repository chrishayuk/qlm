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
}
