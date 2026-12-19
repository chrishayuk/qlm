//! The joint objective F(V) with its exact gradient, and the joint reference optimiser
//! (L-BFGS over the whole table).

use super::row::{RowResult, Status, LS_MAX};
use super::{ReadGraph, Work};
use crate::fit::optim::{armijo, norm, sub, Lbfgs, SearchError};
use qlm_wgraph::linalg::logsumexp;
use rayon::prelude::*;

impl ReadGraph {
    /// F(V) and its gradient (rows x d): the joint reference. Deterministic (fixed position
    /// groups merged in order).
    pub fn objective(&self, vals: &[f64], v0: &[f64], lambda: f64) -> (f64, Vec<f64>, Work) {
        let groups = 64.min(self.n.max(1));
        let parts: Vec<(f64, Vec<f64>)> = (0..groups)
            .into_par_iter()
            .map(|g| {
                let (lo, hi) = (g * self.n / groups, (g + 1) * self.n / groups);
                let mut f = 0.0;
                let mut grad = vec![0.0; self.rows * self.d];
                for t in lo..hi {
                    let mut z = self.logits(t, vals);
                    let s = logsumexp(&z);
                    f += s - z[self.y[t] as usize];
                    // residual p - onehot(y), projected through W_R: g_t = W_R (p - y), a d-vector
                    z.iter_mut().for_each(|x| *x = (*x - s).exp());
                    z[self.y[t] as usize] -= 1.0;
                    let gt: Vec<f64> = (0..self.d)
                        .map(|k| {
                            self.w_r[k * self.v1..(k + 1) * self.v1]
                                .iter()
                                .zip(&z)
                                .map(|(a, b)| a * b)
                                .sum()
                        })
                        .collect();
                    for e in self.fwd_ptr[t]..self.fwd_ptr[t + 1] {
                        let k = self.fwd_tok[e] as usize;
                        for (o, g) in grad[k * self.d..(k + 1) * self.d].iter_mut().zip(&gt) {
                            *o += self.fwd_val[e] * g;
                        }
                    }
                }
                (f, grad)
            })
            .collect();
        let mut f = 0.0;
        let mut grad = vec![0.0; self.rows * self.d];
        for (pf, pg) in parts {
            f += pf;
            grad.iter_mut().zip(&pg).for_each(|(a, b)| *a += b);
        }
        for i in 0..vals.len() {
            let dv = vals[i] - v0[i];
            f += lambda * dv * dv;
            grad[i] += 2.0 * lambda * dv;
        }
        let w = Work {
            positions: self.n as u64,
            products: 2 * self.n as u64,
            updates: 0,
            hessians: 0,
        };
        (f, grad, w)
    }

    /// The joint reference by L-BFGS over the whole table (every row at once), from `vals`.
    #[allow(clippy::too_many_arguments)]
    pub fn joint_lbfgs(
        &self,
        vals: &mut [f64],
        v0: &[f64],
        lambda: f64,
        tol: f64,
        max_steps: usize,
        memory: usize,
        work: &mut Work,
    ) -> RowResult {
        let (f0, mut gr, w) = self.objective(vals, v0, lambda);
        work.add(&w);
        let (mut f, mut steps, mut evals) = (f0, 0, 1);
        let mut hist = Lbfgs::new(memory);
        let mut status = Status::MaxSteps;
        while steps < max_steps {
            if norm(&gr) < tol {
                status = Status::Converged;
                break;
            }
            let dir = hist.direction(&gr);
            let step = armijo(vals, f, &gr, &dir, LS_MAX, |trial| {
                let (ft, gt, w) = self.objective(trial, v0, lambda);
                work.add(&w);
                evals += 1;
                Ok::<_, std::convert::Infallible>((ft, gt))
            });
            let (trial, ft, gt, _) = match step {
                Ok(step) => step,
                Err(SearchError::Dimension(_)) => {
                    status = Status::Dimension;
                    break;
                }
                Err(SearchError::Stalled(_)) => {
                    status = Status::Stalled;
                    break;
                }
            };
            hist.push(sub(&trial, vals), sub(&gt, &gr));
            vals.copy_from_slice(&trial);
            f = ft;
            gr = gt;
            steps += 1;
        }
        if status == Status::MaxSteps && norm(&gr) < tol {
            status = Status::Converged;
        }
        RowResult {
            decrease: f0 - f,
            steps,
            evals,
            grad_norm: norm(&gr),
            status,
        }
    }
}
