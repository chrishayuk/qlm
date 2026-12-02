//! Resource limits, always supplied by the caller.

/// Bounds on the work the ALU will do and the values it will produce.
///
/// - `result_bits`: no numerator or denominator of a result may exceed this many bits.
/// - `work_bits`: no intermediate quantity the operation must form may exceed this many bits.
///   It is checked *before* computing, from the operands' sizes (see the operation table in
///   the crate documentation), so an expensive operation is refused rather than performed. It
///   bounds work, not results: a product of two large rationals whose reduced value is small is
///   still refused if forming it would exceed `work_bits`.
///
/// There is deliberately no `Default`: the bounds are a property of the experiment or
/// deployment, and the caller states them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    result_bits: Option<u64>,
    work_bits: Option<u64>,
}

impl Limits {
    /// Both bounds, in bits.
    pub fn bounded(result_bits: u64, work_bits: u64) -> Limits {
        Limits {
            result_bits: Some(result_bits),
            work_bits: Some(work_bits),
        }
    }

    /// No bounds (memory is the only limit). For tests and trusted callers.
    pub fn unbounded() -> Limits {
        Limits {
            result_bits: None,
            work_bits: None,
        }
    }

    /// The result bound, if any.
    pub fn result_bits(&self) -> Option<u64> {
        self.result_bits
    }

    /// The intermediate-work bound, if any.
    pub fn work_bits(&self) -> Option<u64> {
        self.work_bits
    }
}
