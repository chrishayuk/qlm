//! Shared weighting of temporal edges and successive reads.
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
        }
    }

    /// The weight at `age`.
    #[inline]
    pub fn weight(&self, age: u64) -> f64 {
        match *self {
            Decay::Off => 1.0,
            Decay::PerStep(b) => b.powf(age as f64),
            Decay::HalfLife(h) => 2f64.powf(-(age as f64) / h),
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
