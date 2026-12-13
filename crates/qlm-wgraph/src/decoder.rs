//! The signed log-linear decoder over structured evidence features.
//!
//! The decoder: P(y | x) ∝ exp(Σ_j θ_{j,b} f_j(x, y)), over every token y, with one signed
//! weight per feature j and position bucket b. It is generic: the features are evidence
//! from anything (n-gram log-probabilities, class models, graph reads, roles). It does not
//! know where they came from.
//!
//! **Structured features, exact and memory-bounded.** Most evidence has a background shared
//! across positions, plus a few position-specific exceptions. A feature at one position is:
//! - **background:** `cst + base[y] + table[map[y]]`, where:
//!   - `base` is an optional registered vector shared by all positions (e.g. log of a
//!     unigram);
//!   - `map`/`table` is an optional per-position table indexed by a registered token map (a
//!     class model's log class probabilities, indexed by each token's class);
//! - **overrides:** sparse (token, value) pairs that replace the background;
//! - **dense** (a fallback): an explicit value for every token.
//!
//! Rows are materialised a position at a time, in parallel, and discarded. Memory is the
//! descriptors, not positions × features × vocabulary.
//!
//! **Fitting:** damped Newton per bucket on the log-likelihood, with optional L2.
//! - Sufficient statistics (log-likelihood, gradient, Hessian) are summed over positions in
//!   fixed chunks and merged in chunk order, so they are deterministic.
//! - The step is solved with the Hessian, with backtracking, using the reference's rule
//!   (`q-lm/v5/loglinear.py`).
//! - Convergence is on the per-position objective improvement, and on the gradient norm.

use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Shared vectors referenced by features.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    /// Shared background vectors (each over all tokens).
    pub bases: Vec<Vec<f64>>,
    /// Token maps (each token's index into a per-position table).
    pub maps: Vec<Vec<u32>>,
}

/// One evidence feature at one position.
#[derive(Clone, Debug, Default)]
pub struct Feature {
    pub cst: f64,
    pub base: Option<u32>,
    pub map: Option<u32>,
    pub table: Vec<f64>,
    pub dense: Option<Vec<f64>>,
    /// Sorted by token.
    pub overrides: Vec<(u32, f64)>,
}

impl Feature {
    /// Write this feature's value for every token into `out`.
    pub fn fill(&self, reg: &Registry, out: &mut [f64]) {
        if let Some(d) = &self.dense {
            out.copy_from_slice(d);
            return;
        }
        out.iter_mut().for_each(|x| *x = self.cst);
        if let Some(b) = self.base {
            for (o, v) in out.iter_mut().zip(&reg.bases[b as usize]) {
                *o += v;
            }
        }
        if let Some(m) = self.map {
            for (o, &k) in out.iter_mut().zip(&reg.maps[m as usize]) {
                *o += self.table[k as usize];
            }
        }
        for &(y, v) in &self.overrides {
            out[y as usize] = v;
        }
    }

    /// The value for one token.
    pub fn value(&self, reg: &Registry, y: u32) -> f64 {
        if let Some(d) = &self.dense {
            return d[y as usize];
        }
        if let Ok(i) = self.overrides.binary_search_by_key(&y, |o| o.0) {
            return self.overrides[i].1;
        }
        let mut v = self.cst;
        if let Some(b) = self.base {
            v += reg.bases[b as usize][y as usize];
        }
        if let Some(m) = self.map {
            v += self.table[reg.maps[m as usize][y as usize] as usize];
        }
        v
    }

    /// Bytes held by this descriptor (for the memory report).
    pub fn bytes(&self) -> usize {
        self.dense.as_ref().map_or(0, |d| d.len() * 8)
            + self.overrides.len() * 16
            + self.table.len() * 8
            + 48
    }
}

/// One scored position: its features, the observed token and its bucket.
#[derive(Clone, Debug)]
pub struct Position {
    pub feats: Vec<Feature>,
    pub y: u32,
    pub bucket: usize,
}

/// Log-likelihood (natural), gradient and Hessian, summed over positions.
#[derive(Clone, Debug)]
pub struct Stats {
    pub n: usize,
    pub ll: f64,
    pub grad: Vec<f64>,
    pub hess: Vec<f64>, // J x J, row-major
}

impl Stats {
    fn zero(j: usize) -> Self {
        Stats {
            n: 0,
            ll: 0.0,
            grad: vec![0.0; j],
            hess: vec![0.0; j * j],
        }
    }
    fn add(&mut self, o: &Stats) {
        self.n += o.n;
        self.ll += o.ll;
        self.grad.iter_mut().zip(&o.grad).for_each(|(a, b)| *a += b);
        self.hess.iter_mut().zip(&o.hess).for_each(|(a, b)| *a += b);
    }
}

/// The materialised rows of one position (features x tokens) and its log-partition.
fn position_stats(
    reg: &Registry,
    v1: usize,
    p: &Position,
    w: &[f64],
    rows: &mut Vec<f64>,
    s: &mut Vec<f64>,
    st: &mut Stats,
) {
    let j = w.len();
    rows.resize(j * v1, 0.0);
    for (k, f) in p.feats.iter().enumerate() {
        f.fill(reg, &mut rows[k * v1..(k + 1) * v1]);
    }
    s.clear();
    s.resize(v1, 0.0);
    for k in 0..j {
        let wk = w[k];
        for (sy, r) in s.iter_mut().zip(&rows[k * v1..(k + 1) * v1]) {
            *sy += wk * r;
        }
    }
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut z = 0.0;
    for sy in s.iter_mut() {
        *sy = (*sy - m).exp();
        z += *sy;
    }
    let logz = m + z.ln();
    let inv = 1.0 / z;
    // s now holds unnormalised probabilities; e_k = E_p[f_k]
    let mut e = vec![0.0; j];
    for k in 0..j {
        let r = &rows[k * v1..(k + 1) * v1];
        e[k] = r.iter().zip(s.iter()).map(|(a, b)| a * b).sum::<f64>() * inv;
    }
    let y = p.y as usize;
    let mut sy = 0.0;
    for k in 0..j {
        sy += w[k] * rows[k * v1 + y];
    }
    st.ll += sy - logz;
    st.n += 1;
    for k in 0..j {
        st.grad[k] += rows[k * v1 + y] - e[k];
    }
    for a in 0..j {
        let ra = &rows[a * v1..(a + 1) * v1];
        for b in a..j {
            let rb = &rows[b * v1..(b + 1) * v1];
            let mut c = 0.0;
            for t in 0..v1 {
                c += s[t] * ra[t] * rb[t];
            }
            let cov = c * inv - e[a] * e[b];
            st.hess[a * j + b] -= cov;
            if a != b {
                st.hess[b * j + a] -= cov;
            }
        }
    }
}

/// A fitting dataset: the registry and the positions.
pub struct Dataset {
    pub v1: usize,
    pub reg: Registry,
    pub positions: Vec<Position>,
}

/// Per-iteration record of a fit.
#[derive(Clone, Debug)]
pub struct Iteration {
    pub bucket: usize,
    pub iteration: usize,
    pub ll_per_position: f64,
    pub grad_norm: f64,
    /// The KKT (projected-gradient) residual per position: for a weight held at 0 under nonneg,
    /// only a gradient pushing it up counts. Equal to grad_norm when unconstrained.
    pub kkt: f64,
    pub step: f64,
}

/// Fitting options.
#[derive(Clone, Debug)]
pub struct FitOptions {
    pub max_iters: usize,
    /// Stop when the log-likelihood improves by less than this per position.
    pub tol: f64,
    /// Stop when the gradient's max-norm per position is below this.
    pub grad_tol: f64,
    /// L2 penalty (λ/2)‖θ‖², per position.
    pub l2: f64,
    /// Positions per chunk (the reduction order; fixed for determinism).
    pub chunk: usize,
    /// Constrain every weight to be non-negative (positive-only log-linear decoding): active-set
    /// Newton with projection.
    pub nonneg: bool,
    /// Constrained fits stop when the KKT residual per position falls below this.
    pub kkt_tol: f64,
}

impl Default for FitOptions {
    /// The reference's settings: 25 Newton steps, stop below 1e-7 per position, no L2.
    fn default() -> Self {
        FitOptions {
            max_iters: 25,
            tol: 1e-7,
            grad_tol: 0.0,
            l2: 0.0,
            chunk: 64,
            nonneg: false,
            kkt_tol: 1e-6,
        }
    }
}

impl Dataset {
    pub fn j(&self) -> usize {
        self.positions.first().map_or(0, |p| p.feats.len())
    }

    /// Refuses `j` weights unless every position of the bucket (or of all, if None) has `j` features.
    pub fn check_width(&self, j: usize, bucket: Option<usize>) -> Result<(), String> {
        let of = |p: &&Position| bucket.is_none_or(|b| p.bucket == b);
        match (self.positions.iter().filter(of)).find(|p| p.feats.len() != j) {
            Some(p) => Err(format!(
                "a position has {} features, for {j} weights",
                p.feats.len()
            )),
            None => Ok(()),
        }
    }

    /// Sufficient statistics over the positions of one bucket (or all, if None). Panics unless
    /// every position has one feature per weight ([`Self::check_width`]).
    pub fn stats(&self, w: &[f64], bucket: Option<usize>, chunk: usize) -> Stats {
        let j = w.len();
        if let Err(e) = self.check_width(j, bucket) {
            panic!("{e}");
        }
        let idx: Vec<usize> = (0..self.positions.len())
            .filter(|&i| bucket.is_none_or(|b| self.positions[i].bucket == b))
            .collect();
        let parts: Vec<Stats> = idx
            .par_chunks(chunk.max(1))
            .map(|ch| {
                let (mut rows, mut s, mut st) = (Vec::new(), Vec::new(), Stats::zero(j));
                for &i in ch {
                    position_stats(
                        &self.reg,
                        self.v1,
                        &self.positions[i],
                        w,
                        &mut rows,
                        &mut s,
                        &mut st,
                    );
                }
                st
            })
            .collect();
        let mut tot = Stats::zero(j);
        for p in &parts {
            tot.add(p); // chunk order: deterministic
        }
        tot
    }

    /// Fit one bucket's weights by damped Newton from `w0`. Returns the weights and the
    /// iteration log. `cancel` stops it between iterations.
    pub fn fit_bucket(
        &self,
        bucket: usize,
        w0: &[f64],
        opt: &FitOptions,
        cancel: &AtomicBool,
        mut on_iter: impl FnMut(&Iteration),
    ) -> (Vec<f64>, Vec<Iteration>) {
        let j = w0.len();
        let mut w = w0.to_vec();
        let penal = |st: &mut Stats, w: &[f64]| {
            if opt.l2 > 0.0 {
                let n = st.n as f64;
                st.ll -= 0.5 * opt.l2 * n * w.iter().map(|x| x * x).sum::<f64>();
                for k in 0..j {
                    st.grad[k] -= opt.l2 * n * w[k];
                    st.hess[k * j + k] -= opt.l2 * n;
                }
            }
        };
        let mut st = self.stats(&w, Some(bucket), opt.chunk);
        penal(&mut st, &w);
        let n = st.n.max(1) as f64;
        let mut log = Vec::new();
        for it in 0..opt.max_iters {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            // solve (H - 1e-6 I) step = -g, as the reference. With nonneg, over the free set only:
            // a weight at 0 whose gradient points below 0 is held at 0.
            let free: Vec<usize> = (0..j)
                .filter(|&k| !opt.nonneg || w[k] > 0.0 || st.grad[k] > 0.0)
                .collect();
            let f = free.len();
            let mut step = vec![0.0; j];
            if f > 0 {
                let mut a = vec![0.0; f * f];
                for (r, &kr) in free.iter().enumerate() {
                    for (c, &kc) in free.iter().enumerate() {
                        a[r * f + c] = st.hess[kr * j + kc];
                    }
                    a[r * f + r] -= 1e-6;
                }
                let sub = solve(
                    &a,
                    &free.iter().map(|&k| -st.grad[k]).collect::<Vec<_>>(),
                    f,
                );
                for (r, &k) in free.iter().enumerate() {
                    step[k] = sub[r];
                }
            }
            let mut alpha = 1.0;
            let (mut w2, mut st2);
            loop {
                w2 = w
                    .iter()
                    .zip(&step)
                    .map(|(x, d)| x + alpha * d)
                    .collect::<Vec<_>>();
                if opt.nonneg {
                    w2.iter_mut().for_each(|x| *x = x.max(0.0)); // projection
                }
                st2 = self.stats(&w2, Some(bucket), opt.chunk);
                penal(&mut st2, &w2);
                if st2.ll >= st.ll - 1e-9 || alpha < 1e-4 {
                    break;
                }
                alpha /= 2.0;
            }
            if opt.nonneg && st2.ll <= st.ll {
                // the projected Newton step stalled: fall back to a projected gradient (ascent) step
                let gmax = st
                    .grad
                    .iter()
                    .fold(0.0f64, |m, g| m.max(g.abs()))
                    .max(1e-300);
                let mut beta = 1.0 / gmax;
                for _ in 0..40 {
                    let wg: Vec<f64> = w
                        .iter()
                        .zip(&st.grad)
                        .map(|(x, g)| (x + beta * g).max(0.0))
                        .collect();
                    let mut sg = self.stats(&wg, Some(bucket), opt.chunk);
                    penal(&mut sg, &wg);
                    if sg.ll > st.ll {
                        w2 = wg;
                        st2 = sg;
                        alpha = -beta; // recorded as a negative step: a gradient step was taken
                        break;
                    }
                    beta /= 2.0;
                }
            }
            if opt.nonneg && st2.ll <= st.ll {
                // neither step improves: stop without accepting a non-improving step
                let gn = st.grad.iter().fold(0.0f64, |m, g| m.max(g.abs())) / n;
                let kkt = (0..j)
                    .map(|k| {
                        if w[k] <= 0.0 {
                            st.grad[k].max(0.0)
                        } else {
                            st.grad[k].abs()
                        }
                    })
                    .fold(0.0f64, f64::max)
                    / n;
                let rec = Iteration {
                    bucket,
                    iteration: it + 1,
                    ll_per_position: st.ll / n,
                    grad_norm: gn,
                    kkt,
                    step: 0.0,
                };
                on_iter(&rec);
                log.push(rec);
                break;
            }
            let improvement = st2.ll - st.ll;
            w = w2;
            st = st2;
            let gn = st.grad.iter().fold(0.0f64, |m, g| m.max(g.abs())) / n;
            let kkt = (0..j)
                .map(|k| {
                    if opt.nonneg && w[k] <= 0.0 {
                        st.grad[k].max(0.0)
                    } else {
                        st.grad[k].abs()
                    }
                })
                .fold(0.0f64, f64::max)
                / n;
            let rec = Iteration {
                bucket,
                iteration: it + 1,
                ll_per_position: st.ll / n,
                grad_norm: gn,
                kkt,
                step: alpha,
            };
            on_iter(&rec);
            log.push(rec);
            // Unconstrained: the reference's rule. Constrained: also require the KKT residual to be small.
            let converged = if opt.nonneg {
                kkt < opt.kkt_tol
            } else {
                improvement < opt.tol * n || gn < opt.grad_tol
            };
            if converged || (opt.nonneg && improvement < opt.tol * n && kkt < opt.kkt_tol) {
                break;
            }
        }
        (w, log)
    }

    /// The next-token distribution (probabilities over every token) for given features.
    pub fn distribution(reg: &Registry, v1: usize, feats: &[Feature], w: &[f64]) -> Vec<f64> {
        let mut s = vec![0.0; v1];
        let mut row = vec![0.0; v1];
        for (f, &wk) in feats.iter().zip(w) {
            f.fill(reg, &mut row);
            for (sy, r) in s.iter_mut().zip(&row) {
                *sy += wk * r;
            }
        }
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = s.iter().map(|x| (x - m).exp()).sum();
        s.iter().map(|x| (x - m).exp() / z).collect()
    }

    pub fn bytes(&self) -> usize {
        self.positions
            .iter()
            .map(|p| p.feats.iter().map(Feature::bytes).sum::<usize>() + 32)
            .sum::<usize>()
            + self.reg.bases.iter().map(|b| b.len() * 8).sum::<usize>()
            + self.reg.maps.iter().map(|m| m.len() * 4).sum::<usize>()
    }
}

/// Solve A x = b (A J x J, row-major) by Gaussian elimination with partial pivoting.
fn solve(a: &[f64], b: &[f64], j: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    for c in 0..j {
        let p = (c..j)
            .max_by(|&r1, &r2| {
                m[r1 * j + c]
                    .abs()
                    .partial_cmp(&m[r2 * j + c].abs())
                    .unwrap()
            })
            .unwrap();
        if p != c {
            for k in 0..j {
                m.swap(c * j + k, p * j + k);
            }
            x.swap(c, p);
        }
        let d = m[c * j + c];
        for r in c + 1..j {
            let f = m[r * j + c] / d;
            if f != 0.0 {
                for k in c..j {
                    m[r * j + k] -= f * m[c * j + k];
                }
                x[r] -= f * x[c];
            }
        }
    }
    for c in (0..j).rev() {
        let mut s = x[c];
        for k in c + 1..j {
            s -= m[c * j + k] * x[k];
        }
        x[c] = s / m[c * j + c];
    }
    x
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod nonneg_tests;
