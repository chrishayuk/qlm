//! Contextual-role statistics.

use serde_json::{json, Value};

/// Contextual-role statistics (QLM-BLOCK-001 S1): summed posterior mass per state and summed
/// posterior entropy, over tokens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoleStats {
    /// The model snapshot whose states these are (e.g. a file hash); only identical
    /// snapshots, with the same number of states, may merge.
    pub model: String,
    pub n: u64,
    pub mass: Vec<f64>,
    pub entropy_sum: f64,
}

impl RoleStats {
    pub fn new(k: usize) -> Self {
        RoleStats {
            model: String::new(),
            n: 0,
            mass: vec![0.0; k],
            entropy_sum: 0.0,
        }
    }
    pub fn for_model(k: usize, model: &str) -> Self {
        RoleStats {
            model: model.to_string(),
            ..Self::new(k)
        }
    }
    pub fn add_posterior(&mut self, p: &[f64]) {
        if self.mass.len() < p.len() {
            self.mass.resize(p.len(), 0.0);
        }
        let mut h = 0.0;
        for (m, &x) in self.mass.iter_mut().zip(p) {
            *m += x;
            if x > 0.0 {
                h -= x * x.log2();
            }
        }
        self.entropy_sum += h;
        self.n += 1;
    }
    /// Merge statistics of the same model snapshot; refuses different snapshots or state counts.
    pub fn merge(&mut self, o: &RoleStats) -> Result<(), String> {
        if self.model != o.model || self.mass.len() != o.mass.len() {
            return Err(format!(
                "role statistics of different models cannot merge ({:?} with {} states, {:?} with {})",
                self.model,
                self.mass.len(),
                o.model,
                o.mass.len()
            ));
        }
        for (m, x) in self.mass.iter_mut().zip(&o.mass) {
            *m += x;
        }
        self.entropy_sum += o.entropy_sum;
        self.n += o.n;
        Ok(())
    }
    pub fn to_json(&self) -> Value {
        json!({"model": self.model, "tokens": self.n, "mean_entropy_bits": self.entropy_sum / self.n.max(1) as f64,
               "states_used": self.mass.iter().filter(|&&m| m / self.n.max(1) as f64 > 1e-3).count(),
               "states": self.mass.len()})
    }
}
