//! Counted capability keys: multinomial naive Bayes over symbolic features, by counting.

use std::collections::HashMap;

/// P(capability | features) ∝ P(capability) Π_f P(f | capability), with add-`alpha` smoothing over
/// the feature vocabulary seen in counting. Classes are indices `0..n`.
#[derive(Clone, Debug, PartialEq)]
pub struct CountedKeys {
    n: usize,
    alpha: f64,
    prior: Vec<f64>,
    /// feature → per-class count.
    feat: HashMap<String, Vec<f64>>,
    /// Total feature count per class.
    total: Vec<f64>,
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
            n,
            alpha,
            prior: vec![0.0; n],
            feat: HashMap::new(),
            total: vec![0.0; n],
        })
    }
    pub fn classes(&self) -> usize {
        self.n
    }
    /// Count one example of class `c` with `features` (a feature may repeat).
    pub fn count(&mut self, c: usize, features: &[String]) -> Result<(), String> {
        if c >= self.n {
            return Err(format!("class {c} outside 0..{}", self.n));
        }
        self.prior[c] += 1.0;
        for f in features {
            let row = self
                .feat
                .entry(f.clone())
                .or_insert_with(|| vec![0.0; self.n]);
            row[c] += 1.0;
            self.total[c] += 1.0;
        }
        Ok(())
    }
    /// Log-posterior of every class (normalised); features never counted are ignored.
    pub fn log_posterior(&self, features: &[String]) -> Vec<f64> {
        let v = self.feat.len() as f64;
        let np: f64 = self.prior.iter().sum();
        let mut s: Vec<f64> = (0..self.n)
            .map(|c| ((self.prior[c] + self.alpha) / (np + self.alpha * self.n as f64)).ln())
            .collect();
        for f in features {
            let Some(row) = self.feat.get(f) else {
                continue;
            };
            for c in 0..self.n {
                s[c] += ((row[c] + self.alpha) / (self.total[c] + self.alpha * v)).ln();
            }
        }
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z = m + s.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
        s.iter().map(|x| x - z).collect()
    }
}
