//! Counted binding: which operand fills which input slot of a capability.

use super::keys::CountedKeys;
use std::collections::HashMap;

/// For each (capability, slot), counted P(feature | capability, slot) over operand features
/// (naive Bayes with add-`alpha` smoothing), so a binding of operands to slots scores
/// Σ_slot Σ_f log P(f | cap, slot) − the same under every slot (a log-likelihood ratio against
/// the capability's other slots, which keeps bindings of different arity comparable).
#[derive(Clone, Debug, PartialEq)]
pub struct BindTable {
    alpha: f64,
    /// capability → its slots' counts (one class per slot).
    caps: HashMap<usize, CountedKeys>,
}

impl BindTable {
    pub fn new(alpha: f64) -> Result<Self, String> {
        CountedKeys::new(1, alpha)?;
        Ok(BindTable {
            alpha,
            caps: HashMap::new(),
        })
    }
    /// Count that the operand with `features` filled `slot` of capability `cap` (of `arity` slots).
    pub fn count(
        &mut self,
        cap: usize,
        arity: usize,
        slot: usize,
        features: &[String],
    ) -> Result<(), String> {
        let a = self.alpha;
        let k = match self.caps.entry(cap) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(CountedKeys::new(arity, a)?),
        };
        if k.classes() != arity {
            return Err(format!(
                "capability {cap} counted with arity {} and {arity}",
                k.classes()
            ));
        }
        k.count(slot, features)
    }
    /// Log-score of binding `per_slot[i]` (the features of the operand put in slot i) for `cap`:
    /// Σ_i log P(slot i | features), the slot posterior of each operand. A capability never
    /// counted scores every binding 0 (uniform).
    pub fn score(&self, cap: usize, per_slot: &[&[String]]) -> f64 {
        let Some(k) = self.caps.get(&cap) else {
            return 0.0;
        };
        if k.classes() != per_slot.len() {
            return f64::NEG_INFINITY;
        }
        (per_slot.iter().enumerate())
            .map(|(i, f)| k.log_posterior(f)[i])
            .sum()
    }
}
