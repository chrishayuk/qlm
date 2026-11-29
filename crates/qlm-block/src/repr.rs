//! **Learning value representations by walking the read graph** (QLM-REPRESENTATION-001
//! infrastructure; the experiment itself is research-layer work).
//!
//! For an F1 block with addressing, routes and readout frozen, a training position t's logits are
//! affine in the value table V:
//!
//! ```text
//! z_t = b_t + (A V)_t W_R,   b_t = e(cur_t) W_C + bias,   A_tj = Σ_{slots at t holding token j} α
//! ```
//!
//! so the objective F(V) = Σ_t [lse(z_t) - z_t[y_t]] + λ Σ_j |v_j - v0_j|² (nats, summed over
//! positions) is jointly convex in V, with a unique minimiser for λ > 0.
//!
//! - [`ReadGraph`]: the sparse matrix A from frozen routes, stored forward (position -> tokens) and
//!   in reverse (token -> consumers), with each position's base block and target.
//! - [`ReadGraph::objective`]: F and its exact gradient (the joint reference), parallel and
//!   deterministic.
//! - [`ReadGraph::row_newton`]: one row's damped Newton optimisation over its consumers only, the
//!   graph walk. Consumer logits are cached in bounded chunks; every step aggregates over every
//!   chunk before updating, so chunking bounds memory without changing the algorithm.
//! - [`Work`]: the computational work spent (positions visited, d x V products, V-length updates).
//!
//! The memory (F3) makes the objective non-convex in V; it is refused here.

use crate::model::Model;
use crate::readout::logsumexp;
use crate::route::Policy;
use rayon::prelude::*;

/// Work counters (summed; merge by addition).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    /// Consumer positions whose logits were evaluated.
    pub positions: u64,
    /// Full state-to-vocabulary products (D x V1 or d x V1).
    pub products: u64,
    /// Cached-logit updates (V1-length vector operations).
    pub updates: u64,
}

impl Work {
    pub fn add(&mut self, o: &Work) {
        self.positions += o.positions;
        self.products += o.products;
        self.updates += o.updates;
    }
}

/// The read graph of a set of sentences under frozen routes.
#[derive(Clone, Debug)]
pub struct ReadGraph {
    pub n: usize,
    pub d: usize,
    pub v1: usize,
    pub rows: usize, // value-table rows (tokens incl. END and START)
    /// Forward: position -> (token, A_tj), CSR.
    pub fwd_ptr: Vec<usize>,
    pub fwd_tok: Vec<u32>,
    pub fwd_val: Vec<f64>,
    /// Reverse: token -> (position, A_tj), CSC (the consumers of each value row).
    pub rev_ptr: Vec<usize>,
    pub rev_pos: Vec<u32>,
    pub rev_val: Vec<f64>,
    /// Per position: the target, and b_t = e(cur) W_C + bias (V1 floats are not stored: b_t is
    /// recomputed from the current node, d floats each).
    pub y: Vec<u32>,
    pub cur: Vec<u32>,
    /// The readout's blocks: W_C (d x V1), W_R (d x V1), bias (V1), row-major.
    pub w_c: Vec<f64>,
    pub w_r: Vec<f64>,
    pub bias: Vec<f64>,
    /// The base embedding (for b_t), rows x d.
    pub base: Vec<f64>,
}

impl ReadGraph {
    /// Build from an F1 model and sentences (token ids, END last) with routes fixed by `policy`.
    pub fn build(m: &Model, seqs: &[Vec<usize>], policy: &Policy) -> Result<Self, String> {
        if m.arm.memory {
            return Err("the memory makes the value objective non-convex; ReadGraph is for F1 (attention, no memory)".into());
        }
        if !m.arm.attention {
            return Err("an arm without attention has no reads".into());
        }
        let (d, v1) = (m.d(), m.v1());
        let rows = m.embed.rows();
        let (mut fwd_ptr, mut fwd_tok, mut fwd_val, mut y, mut cur) =
            (vec![0], Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for s in seqs {
            let routes = m.routes(s, policy);
            for t in 0..s.len() {
                let mut acc: Vec<(u32, f64)> = Vec::new();
                for sl in &routes[t] {
                    let tok = s[sl.node] as u32;
                    match acc.iter_mut().find(|(k, _)| *k == tok) {
                        Some(e) => e.1 += sl.weight,
                        None => acc.push((tok, sl.weight)),
                    }
                }
                acc.sort_by_key(|e| e.0);
                for (k, a) in acc {
                    fwd_tok.push(k);
                    fwd_val.push(a);
                }
                fwd_ptr.push(fwd_tok.len());
                y.push(s[t] as u32);
                cur.push(if t == 0 { m.start() } else { s[t - 1] } as u32);
            }
        }
        let n = y.len();
        // reverse index (counting sort by token; positions stay in increasing order)
        let mut cnt = vec![0usize; rows + 1];
        for &k in &fwd_tok {
            cnt[k as usize + 1] += 1;
        }
        for i in 0..rows {
            cnt[i + 1] += cnt[i];
        }
        let rev_ptr = cnt.clone();
        let mut fill = cnt;
        let (mut rev_pos, mut rev_val) = (vec![0u32; fwd_tok.len()], vec![0.0; fwd_tok.len()]);
        for t in 0..n {
            for e in fwd_ptr[t]..fwd_ptr[t + 1] {
                let k = fwd_tok[e] as usize;
                rev_pos[fill[k]] = t as u32;
                rev_val[fill[k]] = fwd_val[e];
                fill[k] += 1;
            }
        }
        let w = &m.readout.w;
        let base: Vec<f64> = (0..rows).flat_map(|k| m.embed.row(k)).collect();
        Ok(ReadGraph {
            n,
            d,
            v1,
            rows,
            fwd_ptr,
            fwd_tok,
            fwd_val,
            rev_ptr,
            rev_pos,
            rev_val,
            y,
            cur,
            w_c: w[..d * v1].to_vec(),
            w_r: w[d * v1..2 * d * v1].to_vec(),
            bias: w[2 * d * v1..].to_vec(),
            base,
        })
    }

    /// The consumers of value row `j`: (positions, A_tj).
    pub fn consumers(&self, j: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.rev_ptr[j], self.rev_ptr[j + 1]);
        (&self.rev_pos[a..b], &self.rev_val[a..b])
    }

    /// x W for a d-vector against a d x V1 block, added into `out`.
    fn add_proj(&self, x: &[f64], w: &[f64], out: &mut [f64]) {
        for (k, &xk) in x.iter().enumerate() {
            if xk != 0.0 {
                for (o, wv) in out.iter_mut().zip(&w[k * self.v1..(k + 1) * self.v1]) {
                    *o += xk * wv;
                }
            }
        }
    }

    /// The read r_t = (A V)_t.
    fn read(&self, t: usize, vals: &[f64]) -> Vec<f64> {
        let mut r = vec![0.0; self.d];
        for e in self.fwd_ptr[t]..self.fwd_ptr[t + 1] {
            let k = self.fwd_tok[e] as usize;
            for (o, v) in r.iter_mut().zip(&vals[k * self.d..(k + 1) * self.d]) {
                *o += self.fwd_val[e] * v;
            }
        }
        r
    }

    /// Logits z_t under value table `vals` (rows x d).
    pub fn logits(&self, t: usize, vals: &[f64]) -> Vec<f64> {
        let c = self.cur[t] as usize;
        let mut z = self.bias.clone();
        self.add_proj(&self.base[c * self.d..(c + 1) * self.d], &self.w_c, &mut z);
        self.add_proj(&self.read(t, vals), &self.w_r, &mut z);
        z
    }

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
        };
        (f, grad, w)
    }

    /// The row's part of F (consumers' loss plus its penalty), its gradient and Hessian, at
    /// v_j = start + delta, from consumer base logits (cached or recomputed in chunks).
    #[allow(clippy::too_many_arguments)]
    fn row_stats(
        &self,
        j: usize,
        vals: &[f64],
        v0: &[f64],
        lambda: f64,
        delta: &[f64],
        max_cached: usize,
        cache: &mut Vec<Vec<f64>>,
        work: &mut Work,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let (pos, a) = self.consumers(j);
        let d = self.d;
        // the shared projection of the change: g = delta W_R (one d x V1 product)
        let mut g = vec![0.0; self.v1];
        self.add_proj(delta, &self.w_r, &mut g);
        work.products += 1;
        let (mut f, mut gr, mut h) = (0.0, vec![0.0; d], vec![0.0; d * d]);
        let cached = pos.len() <= max_cached;
        for (ci, chunk) in pos.chunks(max_cached.max(1)).enumerate() {
            for (i, &t) in chunk.iter().enumerate() {
                let idx = ci * max_cached.max(1) + i;
                let t = t as usize;
                let z0 = if cached && cache.len() > idx {
                    cache[idx].clone()
                } else {
                    work.products += 2;
                    let z = self.logits(t, vals);
                    if cached {
                        cache.push(z.clone());
                    }
                    z
                };
                work.positions += 1;
                work.updates += 1;
                let at = a[idx];
                let mut z: Vec<f64> = z0.iter().zip(&g).map(|(x, y)| x + at * y).collect();
                let s = logsumexp(&z);
                f += s - z[self.y[t] as usize];
                z.iter_mut().for_each(|x| *x = (*x - s).exp()); // p
                                                                // W_R p and W_R diag(p) W_R^T
                let wp: Vec<f64> = (0..d)
                    .map(|k| {
                        self.w_r[k * self.v1..(k + 1) * self.v1]
                            .iter()
                            .zip(&z)
                            .map(|(w, p)| w * p)
                            .sum()
                    })
                    .collect();
                let wy: Vec<f64> = (0..d)
                    .map(|k| self.w_r[k * self.v1 + self.y[t] as usize])
                    .collect();
                for k in 0..d {
                    gr[k] += at * (wp[k] - wy[k]);
                    let rk = &self.w_r[k * self.v1..(k + 1) * self.v1];
                    for l in k..d {
                        let rl = &self.w_r[l * self.v1..(l + 1) * self.v1];
                        let s2: f64 = rk.iter().zip(rl).zip(&z).map(|((x, y), p)| x * y * p).sum();
                        let v = at * at * (s2 - wp[k] * wp[l]);
                        h[k * d + l] += v;
                        if l != k {
                            h[l * d + k] += v;
                        }
                    }
                }
            }
        }
        for k in 0..d {
            let dv = vals[j * d + k] + delta[k] - v0[j * d + k];
            f += lambda * dv * dv;
            gr[k] += 2.0 * lambda * dv;
            h[k * d + k] += 2.0 * lambda;
        }
        (f, gr, h)
    }

    /// Optimise one value row (all others fixed) by damped Newton over its consumers: the graph
    /// walk. Updates `vals` in place; returns (objective decrease of the row's part, Newton steps).
    /// `max_cached` bounds the consumers whose logits are cached; beyond it they are recomputed
    /// in chunks, and every step still aggregates over all consumers.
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
    ) -> (f64, usize) {
        let d = self.d;
        if self.consumers(j).0.is_empty() && vals[j * d..(j + 1) * d] == v0[j * d..(j + 1) * d] {
            return (0.0, 0);
        }
        let mut cache = Vec::new();
        let mut delta = vec![0.0; d];
        let (f0, mut gr, mut h) =
            self.row_stats(j, vals, v0, lambda, &delta, max_cached, &mut cache, work);
        let mut f = f0;
        let mut steps = 0;
        while steps < max_steps {
            let gn = gr.iter().map(|x| x * x).sum::<f64>().sqrt();
            if gn < tol {
                break;
            }
            let step = solve_spd(&h, &gr, d);
            let mut t = 1.0;
            loop {
                let trial: Vec<f64> = delta.iter().zip(&step).map(|(a, s)| a - t * s).collect();
                let (ft, gt, ht) =
                    self.row_stats(j, vals, v0, lambda, &trial, max_cached, &mut cache, work);
                if ft <= f - 1e-4 * t * gr.iter().zip(&step).map(|(a, b)| a * b).sum::<f64>()
                    || t < 1e-10
                {
                    delta = trial;
                    f = ft;
                    gr = gt;
                    h = ht;
                    break;
                }
                t *= 0.5;
            }
            steps += 1;
        }
        for k in 0..d {
            vals[j * d + k] += delta[k];
        }
        (f0 - f, steps)
    }
}

/// Solve H x = g for a symmetric positive-definite H (Cholesky; d is small).
fn solve_spd(h: &[f64], g: &[f64], d: usize) -> Vec<f64> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = h[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                l[i * d + i] = s.max(1e-300).sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    let mut y = vec![0.0; d];
    for i in 0..d {
        let mut s = g[i];
        for k in 0..i {
            s -= l[i * d + k] * y[k];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0.0; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for k in i + 1..d {
            s -= l[k * d + i] * x[k];
        }
        x[i] = s / l[i * d + i];
    }
    x
}
