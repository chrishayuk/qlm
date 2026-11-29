//! **Transform.** An associative key-value memory over the input u = [e_cur; r]:
//! the `soft` nearest keys (squared distance |u|² - 2 u.k + |k|², the reference's form),
//! weights exp(-(d_k - d_0) / tau) normalised, output f = Σ w v_k.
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
}

/// A memory activation: the selected keys (nearest first) and their weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Activation {
    pub keys: Vec<usize>,
    pub weights: Vec<f64>,
}

impl Memory {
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
        }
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

    pub fn activate(&self, u: &[f64]) -> Activation {
        let usq: f64 = u.iter().map(|x| x * x).sum();
        let neg: Vec<f64> = (0..self.len())
            .map(|c| {
                let dot: f64 = u
                    .iter()
                    .zip(&self.keys[c * self.din..(c + 1) * self.din])
                    .map(|(a, b)| a * b)
                    .sum();
                -(usq - 2.0 * dot + self.key_sq[c])
            })
            .collect();
        let keys = top_k(&neg, self.soft, |_, _| true);
        let d0 = -neg[keys[0]];
        let mut w: Vec<f64> = keys
            .iter()
            .map(|&c| (-(-neg[c] - d0) / self.tau).exp())
            .collect();
        let s: f64 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= s);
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
