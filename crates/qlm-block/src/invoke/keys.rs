//! Counted capability keys: multinomial naive Bayes over symbolic features, by counting.

use crate::select::FeatureCounts;

/// P(capability | features) ∝ P(capability) Π_f P(f | capability), with add-`alpha` smoothing over
/// the feature vocabulary seen in counting. Classes are indices `0..n`.
#[derive(Clone, Debug, PartialEq)]
pub struct CountedKeys {
    table: FeatureCounts<Vec<f64>>,
}

impl CountedKeys {
    /// Empty tables over `n` classes with smoothing `alpha` (> 0).
    pub fn new(n: usize, alpha: f64) -> Result<Self, String> {
        if n == 0 {
            return Err("no classes".into());
        }
        if !(alpha > 0.0 && alpha.is_finite()) {
            return Err(format!("alpha {alpha} must be finite and > 0"));
        }
        Ok(CountedKeys {
            table: FeatureCounts::new(alpha, vec![0.; n]),
        })
    }
    pub fn classes(&self) -> usize {
        self.table.prior.len()
    }
    /// Count one example of class `c` with `features` (a feature may repeat).
    pub fn count(&mut self, c: usize, features: &[String]) -> Result<(), String> {
        if c >= self.table.prior.len() {
            return Err(format!("class {c} outside 0..{}", self.table.prior.len()));
        }
        self.table.observe(c, features);
        Ok(())
    }
    /// Log-posterior of every class (normalised); features never counted are ignored.
    pub fn log_posterior(&self, features: &[String]) -> Vec<f64> {
        self.table.posterior(
            features,
            0..self.classes(),
            Some(self.table.prior.iter().sum()),
        )
    }
}
