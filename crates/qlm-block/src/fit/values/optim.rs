//! Small dense numerical helpers for the optimisers: L-BFGS directions, vector operations and
//! a Cholesky solve.

/// The L-BFGS two-loop recursion over the last `memory` curvature pairs (pairs with s.y <= 0
/// are skipped, so the implied inverse Hessian stays positive definite).
pub(in crate::fit) struct Lbfgs {
    memory: usize,
    s: std::collections::VecDeque<Vec<f64>>,
    y: std::collections::VecDeque<Vec<f64>>,
}

impl Lbfgs {
    pub(in crate::fit) fn new(memory: usize) -> Self {
        Lbfgs {
            memory: memory.max(1),
            s: Default::default(),
            y: Default::default(),
        }
    }

    pub(in crate::fit) fn push(&mut self, s: Vec<f64>, y: Vec<f64>) {
        if dot(&s, &y) > 1e-12 * norm(&s) * norm(&y) {
            if self.s.len() == self.memory {
                self.s.pop_front();
                self.y.pop_front();
            }
            self.s.push_back(s);
            self.y.push_back(y);
        }
    }

    pub(in crate::fit) fn direction(&self, g: &[f64]) -> Vec<f64> {
        let mut q = g.to_vec();
        let k = self.s.len();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            let rho = 1.0 / dot(&self.y[i], &self.s[i]);
            alpha[i] = rho * dot(&self.s[i], &q);
            q.iter_mut()
                .zip(&self.y[i])
                .for_each(|(a, b)| *a -= alpha[i] * b);
        }
        if k > 0 {
            let gamma = dot(&self.s[k - 1], &self.y[k - 1]) / dot(&self.y[k - 1], &self.y[k - 1]);
            q.iter_mut().for_each(|x| *x *= gamma);
        } else {
            // first step: a unit-length steepest descent step
            let n = norm(g).max(1e-300);
            q.iter_mut().for_each(|x| *x /= n);
        }
        for i in 0..k {
            let rho = 1.0 / dot(&self.y[i], &self.s[i]);
            let b = rho * dot(&self.y[i], &q);
            q.iter_mut()
                .zip(&self.s[i])
                .for_each(|(a, s)| *a += (alpha[i] - b) * s);
        }
        q.iter_mut().for_each(|x| *x = -*x);
        q
    }
}

pub(in crate::fit) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(in crate::fit) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub(in crate::fit) fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}
