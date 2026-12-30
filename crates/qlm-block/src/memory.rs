//! **Transform.** An associative key-value memory over the input u = [e_cur; r]: the nearest
//! keys, weights exp(-(d_k - d_0) / tau) normalised, output f = Σ w v_k.
//!
//! Two versioned semantics (the saved model says which; specification in
//! `q-lm/docs/qlm-block-parity-001-plan.md`, "Memory semantics v2"):
//! - **v1** (every earlier model): the `soft` nearest keys by |u|² - 2 u.k + |k|² (the
//!   reference's expansion), ties by key index.
//! - **v2:** the min(`soft`, K) nearest keys by the direct distance Σ (u_i - k_i)², ties by key
//!   index. Keys are unique, every key has training support, and tau is positive and finite
//!   ([`Memory::validate_v2`]).
//!
//! Nearest-key lookup uses the same selection rule as attention ([`crate::address::top_k`]).

use crate::address::top_k;

#[derive(Clone, Debug)]
pub struct Memory {
    pub din: usize,
    pub d: usize,
    pub keys: Vec<f64>, // K x din
    pub vals: Vec<f64>, // K x d
    pub key_sq: Vec<f64>,
    pub tau: f64,
    pub soft: usize,
    /// Memory semantics version (1 or 2).
    pub semantics: u32,
    /// The training positions behind each key, where they were recorded. Version 2 asks for them of a saved model.
    pub support: Option<Support>,
}

/// How many training positions each key was fitted on, and how many were assigned in all.
#[derive(Clone, Debug, PartialEq)]
pub struct Support {
    pub counts: Vec<f64>,
    pub positions: f64,
}

/// A memory activation: the selected keys (nearest first) and their weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Activation {
    pub keys: Vec<usize>,
    pub weights: Vec<f64>,
}

impl Memory {
    /// A v1 memory.
    pub fn new(
        din: usize,
        d: usize,
        keys: Vec<f64>,
        vals: Vec<f64>,
        tau: f64,
        soft: usize,
    ) -> Self {
        let key_sq = keys
            .chunks(din)
            .map(|k| k.iter().map(|x| x * x).sum())
            .collect();
        Memory {
            din,
            d,
            keys,
            vals,
            key_sq,
            tau,
            soft,
            semantics: 1,
            support: None,
        }
    }

    /// The same memory under semantics v2.
    pub fn v2(mut self) -> Self {
        self.semantics = 2;
        self
    }

    /// The same memory with its keys' support, held to version 2's contract ([`Memory::validate_v2`]).
    pub fn supported(mut self, support: Support) -> Result<Self, String> {
        self.validate_v2(&support.counts, support.positions)?;
        self.support = Some(support);
        Ok(self)
    }

    /// What any activation needs: a key, a positive retrieval budget, and tau positive and finite.
    pub fn validate(&self) -> Result<(), String> {
        if self.is_empty() {
            return Err("the memory has no keys".into());
        }
        if self.soft == 0 {
            return Err("the retrieval budget (soft) is 0".into());
        }
        if !(self.tau > 0.0 && self.tau.is_finite()) {
            return Err(format!("tau {} is not positive and finite", self.tau));
        }
        Ok(())
    }

    /// The v2 contract: a positive retrieval budget; finite keys and values; unique keys; every
    /// key supported by a whole, finite number of training positions (>= 1), the counts summing
    /// to `positions` (every assigned training position); tau positive and finite.
    pub fn validate_v2(&self, counts: &[f64], positions: f64) -> Result<(), String> {
        self.validate()?;
        if let Some(i) = self.keys.iter().position(|x| !x.is_finite()) {
            return Err(format!("key {} has a non-finite coordinate", i / self.din));
        }
        if let Some(i) = self.vals.iter().position(|x| !x.is_finite()) {
            return Err(format!(
                "value {} has a non-finite entry",
                i / self.d.max(1)
            ));
        }
        if counts.len() != self.len() {
            return Err(format!(
                "{} key counts for {} keys",
                counts.len(),
                self.len()
            ));
        }
        if let Some(c) = counts
            .iter()
            .position(|&c| !(c.is_finite() && c >= 1.0 && c.fract() == 0.0))
        {
            return Err(format!(
                "key {c} has no valid training support (count {}; a whole number >= 1 is required)",
                counts[c]
            ));
        }
        let total: f64 = counts.iter().sum();
        if total != positions {
            return Err(format!(
                "key counts sum to {total}, but {positions} training positions were assigned"
            ));
        }
        let row = |c: usize| &self.keys[c * self.din..(c + 1) * self.din];
        let mut idx: Vec<usize> = (0..self.len()).collect();
        idx.sort_by(|&a, &b| {
            row(a)
                .partial_cmp(row(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if let Some(w) = idx.windows(2).find(|w| row(w[0]) == row(w[1])) {
            return Err(format!(
                "keys {} and {} are identical",
                w[0].min(w[1]),
                w[0].max(w[1])
            ));
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.key_sq.len()
    }

    pub fn is_empty(&self) -> bool {
        self.key_sq.is_empty()
    }

    pub fn set_key(&mut self, c: usize, k: &[f64]) {
        self.keys[c * self.din..(c + 1) * self.din].copy_from_slice(k);
        self.key_sq[c] = k.iter().map(|x| x * x).sum();
    }

    pub fn set_value(&mut self, c: usize, v: &[f64]) {
        self.vals[c * self.d..(c + 1) * self.d].copy_from_slice(v);
    }

    /// Negated distances to every key, under this memory's semantics.
    fn neg_distances(&self, u: &[f64]) -> Vec<f64> {
        if self.semantics == 2 {
            return (0..self.len())
                .map(|c| {
                    let k = &self.keys[c * self.din..(c + 1) * self.din];
                    -u.iter().zip(k).map(|(x, y)| (x - y) * (x - y)).sum::<f64>()
                })
                .collect();
        }
        let usq: f64 = u.iter().map(|x| x * x).sum();
        (0..self.len())
            .map(|c| {
                let dot: f64 = u
                    .iter()
                    .zip(&self.keys[c * self.din..(c + 1) * self.din])
                    .map(|(a, b)| a * b)
                    .sum();
                -(usq - 2.0 * dot + self.key_sq[c])
            })
            .collect()
    }

    pub fn activate(&self, u: &[f64]) -> Activation {
        let neg = self.neg_distances(u);
        let s = if self.semantics == 2 {
            self.soft.min(self.len())
        } else {
            self.soft
        };
        let keys = top_k(&neg, s, |_, _| true); // descending -distance, ties by key index
        let d0 = -neg[keys[0]];
        let mut w: Vec<f64> = keys
            .iter()
            .map(|&c| (-(-neg[c] - d0) / self.tau).exp())
            .collect();
        let z: f64 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= z);
        Activation { keys, weights: w }
    }

    pub fn output(&self, a: &Activation) -> Vec<f64> {
        let mut f = vec![0.0; self.d];
        for (&c, &w) in a.keys.iter().zip(&a.weights) {
            for (o, v) in f.iter_mut().zip(&self.vals[c * self.d..(c + 1) * self.d]) {
                *o += w * v;
            }
        }
        f
    }
}
