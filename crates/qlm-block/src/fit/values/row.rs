//! The graph walk's row optimisers: one value row, all others fixed, over its consumers only
//! (damped Newton, L-BFGS), with an Armijo line search that rejects steps without sufficient
//! decrease.

use super::optim::{norm, sub, Lbfgs};
use super::{ReadGraph, Work};
use qlm_wgraph::factorise::Cholesky;
use qlm_wgraph::linalg::logsumexp;
use rayon::prelude::*;

impl ReadGraph {
    /// The row's part of F (consumers' loss plus its penalty) and its gradient at
    /// v_j = start + delta, and the Hessian only when `hess` (it costs O(d^2 V1) per consumer, so
    /// it is never formed for a line-search trial). Consumer base logits are cached when there
    /// are at most `max_cached` consumers, otherwise recomputed per evaluation; every evaluation
    /// aggregates over all consumers, in fixed blocks evaluated in parallel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn row_eval(
        &self,
        j: usize,
        vals: &[f64],
        v0: &[f64],
        lambda: f64,
        delta: &[f64],
        hess: bool,
        max_cached: usize,
        cache: &mut Vec<Vec<f64>>,
        work: &mut Work,
    ) -> (f64, Vec<f64>, Option<Vec<f64>>) {
        let (pos, a) = self.consumers(j);
        let d = self.d;
        // the shared projection of the change: g = delta W_R (one d x V1 product)
        let mut g = vec![0.0; self.v1];
        self.add_proj(delta, &self.w_r, &mut g);
        work.products += 1;
        if hess {
            work.hessians += pos.len() as u64;
        }
        let cached = pos.len() <= max_cached;
        if cached && cache.is_empty() && !pos.is_empty() {
            // the consumers' base logits, once per row optimisation (parallel, in order)
            *cache = pos
                .par_iter()
                .map(|&t| self.logits(t as usize, vals))
                .collect();
            work.products += 2 * pos.len() as u64;
        }
        if !cached {
            work.products += 2 * pos.len() as u64; // recomputed for every evaluation
        }
        work.positions += pos.len() as u64;
        work.updates += pos.len() as u64;
        work.products += pos.len() as u64; // the gradient projection W_R p, per consumer
                                           // fixed blocks of consumers, evaluated in parallel and summed in block order: the
                                           // result is identical for any thread count
        let nb = pos.len().div_ceil(CONSUMER_BLOCK);
        let parts: Vec<(f64, Vec<f64>, Vec<f64>)> = (0..nb)
            .into_par_iter()
            .map(|bi| {
                let (lo, hi) = (
                    bi * CONSUMER_BLOCK,
                    ((bi + 1) * CONSUMER_BLOCK).min(pos.len()),
                );
                let (mut f, mut gr) = (0.0, vec![0.0; d]);
                let mut h = if hess { vec![0.0; d * d] } else { Vec::new() };
                for idx in lo..hi {
                    let t = pos[idx] as usize;
                    let fresh;
                    let z0: &[f64] = if cached {
                        &cache[idx]
                    } else {
                        fresh = self.logits(t, vals);
                        &fresh
                    };
                    let at = a[idx];
                    let mut z: Vec<f64> = z0.iter().zip(&g).map(|(x, y)| x + at * y).collect();
                    let s = logsumexp(&z);
                    f += s - z[self.y[t] as usize];
                    z.iter_mut().for_each(|x| *x = (*x - s).exp()); // p
                    let wp: Vec<f64> = (0..d)
                        .map(|k| {
                            self.w_r[k * self.v1..(k + 1) * self.v1]
                                .iter()
                                .zip(&z)
                                .map(|(w, p)| w * p)
                                .sum()
                        })
                        .collect();
                    let yt = self.y[t] as usize;
                    for k in 0..d {
                        gr[k] += at * (wp[k] - self.w_r[k * self.v1 + yt]);
                    }
                    if hess {
                        // W_R diag(p) W_R^T - (W_R p)(W_R p)^T
                        for k in 0..d {
                            let rk = &self.w_r[k * self.v1..(k + 1) * self.v1];
                            for l in k..d {
                                let rl = &self.w_r[l * self.v1..(l + 1) * self.v1];
                                let s2: f64 =
                                    rk.iter().zip(rl).zip(&z).map(|((x, y), p)| x * y * p).sum();
                                let v = at * at * (s2 - wp[k] * wp[l]);
                                h[k * d + l] += v;
                                if l != k {
                                    h[l * d + k] += v;
                                }
                            }
                        }
                    }
                }
                (f, gr, h)
            })
            .collect();
        let (mut f, mut gr) = (0.0, vec![0.0; d]);
        let mut h = if hess { vec![0.0; d * d] } else { Vec::new() };
        for (pf, pg, ph) in parts {
            f += pf;
            gr.iter_mut().zip(&pg).for_each(|(x, y)| *x += y);
            h.iter_mut().zip(&ph).for_each(|(x, y)| *x += y);
        }
        for k in 0..d {
            let dv = vals[j * d + k] + delta[k] - v0[j * d + k];
            f += lambda * dv * dv;
            gr[k] += 2.0 * lambda * dv;
            if hess {
                h[k * d + k] += 2.0 * lambda;
            }
        }
        (f, gr, hess.then_some(h))
    }

    /// Optimise one value row (all others fixed) by damped Newton over its consumers: the graph
    /// walk's local correctness reference. The Hessian is formed once per accepted point, never for
    /// a line-search trial; a step that finds no sufficient decrease is rejected (the row keeps its
    /// best point and the result says it stalled). Updates `vals` in place.
    #[allow(clippy::too_many_arguments)]
    pub fn row_newton(
        &self,
        j: usize,
        vals: &mut [f64],
        v0: &[f64],
        lambda: f64,
        max_cached: usize,
        tol: f64,
        max_steps: usize,
        work: &mut Work,
    ) -> RowResult {
        let o = RowOpts {
            method: Method::Newton,
            lambda,
            tol,
            max_steps,
            max_cached,
        };
        self.row_apply(j, vals, v0, &o, work)
    }

    /// Optimise one value row by limited-memory BFGS (`memory` curvature pairs) over its
    /// consumers: only the row's loss and gradient, O(C d V1) per evaluation, no Hessian. A step
    /// without sufficient decrease is rejected, as in [`ReadGraph::row_newton`].
    #[allow(clippy::too_many_arguments)]
    pub fn row_lbfgs(
        &self,
        j: usize,
        vals: &mut [f64],
        v0: &[f64],
        lambda: f64,
        max_cached: usize,
        tol: f64,
        max_steps: usize,
        memory: usize,
        work: &mut Work,
    ) -> RowResult {
        let o = RowOpts {
            method: Method::Lbfgs { memory },
            lambda,
            tol,
            max_steps,
            max_cached,
        };
        self.row_apply(j, vals, v0, &o, work)
    }

    pub(super) fn row_apply(
        &self,
        j: usize,
        vals: &mut [f64],
        v0: &[f64],
        o: &RowOpts,
        work: &mut Work,
    ) -> RowResult {
        let (delta, r) = self.row_delta(j, vals, v0, o, work);
        let d = self.d;
        vals[j * d..(j + 1) * d]
            .iter_mut()
            .zip(&delta)
            .for_each(|(v, x)| *v += x);
        r
    }

    /// The optimised change to row j (the table is read, not written).
    pub fn row_delta(
        &self,
        j: usize,
        vals: &[f64],
        v0: &[f64],
        o: &RowOpts,
        work: &mut Work,
    ) -> (Vec<f64>, RowResult) {
        let d = self.d;
        let lambda = o.lambda;
        if self.consumers(j).0.is_empty() && vals[j * d..(j + 1) * d] == v0[j * d..(j + 1) * d] {
            return (vec![0.0; d], RowResult::untouched());
        }
        let newton = matches!(o.method, Method::Newton);
        let mut cache = Vec::new();
        let mut delta = vec![0.0; d];
        let (f0, mut gr, mut h) = self.row_eval(
            j,
            vals,
            v0,
            lambda,
            &delta,
            newton,
            o.max_cached,
            &mut cache,
            work,
        );
        let mut hist = Lbfgs::new(match o.method {
            Method::Lbfgs { memory } => memory,
            Method::Newton => 1,
        });
        let (mut f, mut steps, mut evals) = (f0, 0, 1);
        let mut status = Status::MaxSteps;
        while steps < o.max_steps {
            if norm(&gr) < o.tol {
                status = Status::Converged;
                break;
            }
            let dir: Vec<f64> = match &h {
                // a Hessian that is not positive definite gives no Newton step: the row stops where it is
                Some(h) => match Cholesky::factor(h, d).and_then(|c| c.solve(&gr)) {
                    Ok(x) => x.iter().map(|x| -x).collect(),
                    Err(_) => {
                        status = Status::Indefinite;
                        break;
                    }
                },
                None => hist.direction(&gr),
            };
            match self.backtrack(
                j,
                vals,
                v0,
                lambda,
                &delta,
                f,
                &gr,
                &dir,
                o.max_cached,
                &mut cache,
                work,
            ) {
                Ok((trial, ft, gt, ne)) => {
                    evals += ne;
                    if !newton {
                        hist.push(sub(&trial, &delta), sub(&gt, &gr));
                    }
                    delta = trial;
                    f = ft;
                    gr = gt;
                    if newton {
                        h = self
                            .row_eval(
                                j,
                                vals,
                                v0,
                                lambda,
                                &delta,
                                true,
                                o.max_cached,
                                &mut cache,
                                work,
                            )
                            .2;
                        evals += 1;
                    }
                    steps += 1;
                }
                Err(ne) => {
                    evals += ne;
                    status = Status::Stalled;
                    break;
                }
            }
        }
        if status == Status::MaxSteps && norm(&gr) < o.tol {
            status = Status::Converged;
        }
        let r = RowResult {
            decrease: f0 - f,
            steps,
            evals,
            grad_norm: norm(&gr),
            status,
        };
        (delta, r)
    }

    /// Armijo backtracking from delta along a descent direction: the accepted (delta, f, grad,
    /// evaluations), or `Err(trials)` if no step of length >= 2^-LS_MAX gives sufficient (and strict:
    /// a step that leaves F unchanged in floating point is not a decrease) decrease, or the
    /// direction is not a descent direction. A rejected search changes nothing. Near the optimum
    /// this is how the floating-point floor shows: decreases below F's precision cannot be
    /// verified, and the result is `Stalled` with a small gradient norm.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn backtrack(
        &self,
        j: usize,
        vals: &[f64],
        v0: &[f64],
        lambda: f64,
        delta: &[f64],
        f: f64,
        gr: &[f64],
        dir: &[f64],
        max_cached: usize,
        cache: &mut Vec<Vec<f64>>,
        work: &mut Work,
    ) -> Result<(Vec<f64>, f64, Vec<f64>, usize), usize> {
        let slope: f64 = gr.iter().zip(dir).map(|(a, b)| a * b).sum();
        if slope.is_nan() || slope >= 0.0 {
            return Err(0);
        }
        let mut t = 1.0;
        for k in 1..=LS_MAX {
            let trial: Vec<f64> = delta.iter().zip(dir).map(|(a, s)| a + t * s).collect();
            let (ft, gt, _) =
                self.row_eval(j, vals, v0, lambda, &trial, false, max_cached, cache, work);
            if ft.is_finite() && ft < f && ft <= f + 1e-4 * t * slope {
                return Ok((trial, ft, gt, k));
            }
            t *= 0.5;
        }
        Err(LS_MAX)
    }
}

/// A row optimiser.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Damped Newton (the local correctness reference).
    Newton,
    /// Limited-memory BFGS with `memory` curvature pairs.
    Lbfgs { memory: usize },
}

/// Options for row optimisation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowOpts {
    pub method: Method,
    /// The L2 anchor weight: F includes lambda |v_j - v0_j|^2.
    pub lambda: f64,
    /// Gradient-norm tolerance.
    pub tol: f64,
    /// Accepted steps per row.
    pub max_steps: usize,
    /// Consumers whose logits are cached; beyond it they are recomputed in chunks.
    pub max_cached: usize,
}

/// Consumers per parallel block in a row evaluation (fixed, so sums are thread-count independent).
pub const CONSUMER_BLOCK: usize = 64;

/// Backtracking halvings before a step is rejected.
pub const LS_MAX: usize = 40;

/// How a row (or joint) optimisation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The gradient norm fell below the tolerance.
    Converged,
    /// The step budget ran out first.
    MaxSteps,
    /// A line search found no sufficient decrease; that step was rejected (also how the
    /// floating-point floor shows near an optimum: check `grad_norm`).
    Stalled,
    /// The row has no consumers and sits at its anchor: nothing to do.
    Untouched,
    /// Newton's Hessian was not positive definite, so there was no Newton step; the row stops at its last accepted
    /// point (before, the pivot was clamped and the step solved a different system).
    Indefinite,
}

/// The outcome of one optimisation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowResult {
    /// Decrease of the optimised part of F (never negative: rejected steps are not taken).
    pub decrease: f64,
    /// Accepted steps.
    pub steps: usize,
    /// Function evaluations (including rejected line-search trials).
    pub evals: usize,
    /// Gradient norm at the returned point.
    pub grad_norm: f64,
    pub status: Status,
}

impl RowResult {
    pub(super) fn untouched() -> Self {
        RowResult {
            decrease: 0.0,
            steps: 0,
            evals: 0,
            grad_norm: 0.0,
            status: Status::Untouched,
        }
    }
}
