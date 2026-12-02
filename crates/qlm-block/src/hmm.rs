//! **The HMM of contextual roles** (QLM-BLOCK-001 S1): a discrete HMM over tokens with start
//! distribution `pi` (K), transitions `a` (K x K, row from-state) and emissions `e` (K x V1,
//! V1 = vocabulary + END). Dense row-major `Vec<f64>`.
//!
//! The semantics are `q-lm/v5/hmm.py`'s:
//! - the predictive state before the first token is `pi`;
//! - after reading token y: post = pred * E[:, y], normalised; next pred = post @ A;
//! - P(y | prefix) = pred @ E[:, y].
//!
//! [`Hmm::filter_step`] is the one implementation of that forward filter. The role block
//! ([`crate::role::Role`]), the per-sentence forward pass, the full next-token distribution and
//! Baum-Welch's scaled forward pass ([`crate::fit::hmm`]) all run it.
//!
//! The Python reference uses numpy's matrix products, whose summation order is BLAS's, so
//! parity with it is to a tolerance (1e-12 relative), not bit-identity.

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Hmm {
    pub k: usize,
    pub v1: usize,
    pub pi: Vec<f64>,
    pub a: Vec<f64>,
    pub e: Vec<f64>,
}

/// One sentence's forward pass: role posteriors after each token, and each token's probability.
pub struct Forward {
    pub posteriors: Vec<Vec<f64>>,
    pub probs: Vec<f64>,
}

impl Hmm {
    pub fn new(k: usize, v1: usize, pi: Vec<f64>, a: Vec<f64>, e: Vec<f64>) -> Self {
        assert_eq!(pi.len(), k);
        assert_eq!(a.len(), k * k);
        assert_eq!(e.len(), k * v1);
        Hmm { k, v1, pi, a, e }
    }

    #[inline]
    pub(crate) fn emit(&self, s: usize, y: usize) -> f64 {
        self.e[s * self.v1 + y]
    }

    /// out = post @ A (rows with zero posterior are skipped).
    pub(crate) fn step(&self, post: &[f64], out: &mut [f64]) {
        out.iter_mut().for_each(|x| *x = 0.0);
        for (i, &p) in post.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            let row = &self.a[i * self.k..(i + 1) * self.k];
            for (o, &aij) in out.iter_mut().zip(row) {
                *o += p * aij;
            }
        }
    }

    /// One step of the forward filter: read token `y` given the predictive state `pred`.
    /// Writes the posterior after `y` into `post`, replaces `pred` with the next predictive
    /// state (post @ A) and returns P(y | prefix), the posterior's normaliser.
    pub fn filter_step(&self, pred: &mut [f64], post: &mut [f64], y: usize) -> f64 {
        let mut z = 0.0;
        for s in 0..self.k {
            let v = pred[s] * self.emit(s, y);
            post[s] = v;
            z += v;
        }
        post.iter_mut().for_each(|x| *x /= z);
        self.step(post, pred);
        z
    }

    pub fn forward(&self, ids: &[usize]) -> Forward {
        let mut pred = self.pi.clone();
        let mut post = vec![0.0; self.k];
        let (mut posteriors, mut probs) =
            (Vec::with_capacity(ids.len()), Vec::with_capacity(ids.len()));
        for &y in ids {
            probs.push(self.filter_step(&mut pred, &mut post, y));
            posteriors.push(post.clone());
        }
        Forward { posteriors, probs }
    }

    /// P(next token | sentence prefix) over all V1 tokens.
    pub fn full_dist(&self, prefix: &[usize]) -> Vec<f64> {
        let mut pred = self.pi.clone();
        let mut post = vec![0.0; self.k];
        for &y in prefix {
            self.filter_step(&mut pred, &mut post, y);
        }
        let mut out = vec![0.0; self.v1];
        for (s, &p) in pred.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            for (o, &x) in out.iter_mut().zip(&self.e[s * self.v1..(s + 1) * self.v1]) {
                *o += p * x;
            }
        }
        out
    }

    /// Log-likelihood (natural log) of sentences (each including its END token).
    pub fn log_likelihood(&self, sents: &[Vec<usize>]) -> f64 {
        sents
            .par_iter()
            .map(|s| self.forward(s).probs.iter().map(|p| p.ln()).sum::<f64>())
            .sum()
    }
}
