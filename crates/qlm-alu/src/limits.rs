//! Resource limits, always supplied by the caller.

/// Bounds on the size of values the ALU will produce.
///
/// There is deliberately no `Default`: the bound is a property of the experiment or deployment,
/// and the caller states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    max_bits: Option<u64>,
}

impl Limits {
    /// Results whose numerator or denominator would exceed `max_bits` bits are refused.
    pub fn max_bits(max_bits: u64) -> Limits {
        Limits {
            max_bits: Some(max_bits),
        }
    }

    /// No size bound (memory is the only limit). For tests and trusted callers.
    pub fn unbounded() -> Limits {
        Limits { max_bits: None }
    }

    /// The bit bound, if any.
    pub fn bit_limit(&self) -> Option<u64> {
        self.max_bits
    }
}
