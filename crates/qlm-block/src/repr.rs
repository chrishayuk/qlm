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
//! - Row optimisers, the graph walk (one row, all others fixed, over its consumers only):
//!   [`ReadGraph::row_newton`] (damped Newton, the local correctness reference; Hessian
//!   O(C d^2 V1), formed only at accepted points) and [`ReadGraph::row_lbfgs`] (loss and gradient
//!   only, O(C d V1) per evaluation). Consumer logits are cached in bounded chunks; every
//!   evaluation aggregates over every chunk, so chunking bounds memory without changing the
//!   algorithm. Line searches reject steps without sufficient decrease.
//! - [`ReadGraph::joint_lbfgs`]: L-BFGS over the whole table, the global reference.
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
    /// Full state-to-vocabulary products (D x V1 or d x V1), forward and gradient projections.
    pub products: u64,
    /// Cached-logit updates (V1-length vector operations).
    pub updates: u64,
    /// Per-consumer Hessian contributions (d^2 x V1 each: Newton's dominant cost).
    pub hessians: u64,
}

impl Work {
    pub fn add(&mut self, o: &Work) {
        self.positions += o.positions;
        self.products += o.products;
        self.updates += o.updates;
        self.hessians += o.hessians;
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
    /// The base embedding (for b_t), embedding rows x d.
    pub base: Vec<f64>,
    /// A fixed part of each read (n x d), when the learned rows are an addition to the model's
    /// own value table (shared corrections): r_t = fixed_t + (A V)_t.
    pub fixed: Option<Vec<f64>>,
}

impl ReadGraph {
    /// Build from an F1 model and sentences (token ids, END last) with routes fixed by `policy`.
    /// The learned rows are the value table itself: token j reads row j.
    pub fn build(m: &Model, seqs: &[Vec<usize>], policy: &Policy) -> Result<Self, String> {
        Self::build_mapped(m, seqs, policy, None, false)
    }

    /// Build with shared learned rows: token j reads learned row `row_of[j]` (for example its
    /// learned class), A aggregated by learned row. With `fixed`, the model's own value table is
    /// kept as a fixed part of every read, r_t = (A E)_t + (A_mapped U)_t, so the learned rows
    /// are corrections shared by the tokens mapped to them (still affine in U: F stays convex).
    pub fn build_mapped(
        m: &Model,
        seqs: &[Vec<usize>],
        policy: &Policy,
        row_of: Option<(&[usize], usize)>,
        fixed: bool,
    ) -> Result<Self, String> {
        if m.arm.memory {
            return Err("the memory makes the value objective non-convex; ReadGraph is for F1 (attention, no memory)".into());
        }
        if !m.arm.attention {
            return Err("an arm without attention has no reads".into());
        }
        let (d, v1) = (m.d(), m.v1());
        let erows = m.embed.rows();
        let (map, rows): (Vec<usize>, usize) = match row_of {
            None => ((0..erows).collect(), erows),
            Some((r, k)) => {
                if r.len() != erows || r.iter().any(|&x| x >= k) {
                    return Err(format!(
                        "row_of maps every embedding row ({erows}) into 0..{k}"
                    ));
                }
                (r.to_vec(), k)
            }
        };
        let vt = m.value_table();
        let mut fixed_read = Vec::new();
        let (mut fwd_ptr, mut fwd_tok, mut fwd_val, mut y, mut cur) =
            (vec![0], Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for s in seqs {
            let routes = m.routes(s, policy);
            for t in 0..s.len() {
                let mut acc: Vec<(u32, f64)> = Vec::new();
                if fixed {
                    let mut r = vec![0.0; d];
                    for sl in &routes[t] {
                        for (o, v) in r.iter_mut().zip(vt.row(crate::route::node_token(
                            s,
                            sl.node,
                            m.start(),
                        ))) {
                            *o += sl.weight * v;
                        }
                    }
                    fixed_read.extend(r);
                }
                for sl in &routes[t] {
                    let tok = map[crate::route::node_token(s, sl.node, m.start())] as u32;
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
        let base: Vec<f64> = (0..erows).flat_map(|k| m.embed.row(k)).collect();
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
            fixed: fixed.then_some(fixed_read),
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

    /// The read r_t = fixed_t + (A V)_t.
    fn read(&self, t: usize, vals: &[f64]) -> Vec<f64> {
        let mut r = match &self.fixed {
            Some(f) => f[t * self.d..(t + 1) * self.d].to_vec(),
            None => vec![0.0; self.d],
        };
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
            hessians: 0,
        };
        (f, grad, w)
    }

    /// The row's part of F (consumers' loss plus its penalty) and its gradient at
    /// v_j = start + delta, and the Hessian only when `hess` (it costs O(d^2 V1) per consumer, so
    /// it is never formed for a line-search trial). Consumer base logits are cached when there
    /// are at most `max_cached` consumers, otherwise recomputed per evaluation; every evaluation
    /// aggregates over all consumers, in fixed blocks evaluated in parallel.
    #[allow(clippy::too_many_arguments)]
    fn row_eval(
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

    fn row_apply(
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
                Some(h) => solve_spd(h, &gr, d).iter().map(|x| -x).collect(),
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

    /// Colour classes of the value rows: no two rows in a class are read at a common position,
    /// so their parts of F are independent and they can be optimised at once. Greedy, rows in
    /// decreasing consumer count (ties by id); rows without consumers are left out.
    pub fn colour_classes(&self) -> Vec<Vec<usize>> {
        let mut order: Vec<usize> = (0..self.rows)
            .filter(|&j| !self.consumers(j).0.is_empty())
            .collect();
        order.sort_by_key(|&j| (std::cmp::Reverse(self.consumers(j).0.len()), j));
        let mut colour = vec![usize::MAX; self.rows];
        let mut classes: Vec<Vec<usize>> = Vec::new();
        let mut used = Vec::new();
        for j in order {
            used.clear();
            for &t in self.consumers(j).0 {
                let t = t as usize;
                for e in self.fwd_ptr[t]..self.fwd_ptr[t + 1] {
                    let c = colour[self.fwd_tok[e] as usize];
                    if c != usize::MAX {
                        used.push(c);
                    }
                }
            }
            used.sort_unstable();
            used.dedup();
            let c = used
                .iter()
                .enumerate()
                .find(|(i, &c)| *i != c)
                .map(|(i, _)| i)
                .unwrap_or(used.len());
            colour[j] = c;
            if c == classes.len() {
                classes.push(Vec::new());
            }
            classes[c].push(j);
        }
        classes
    }

    /// One sweep: each class in turn, its rows optimised in parallel against the current table.
    /// Equal, bit for bit, to optimising the rows one at a time in class order (rows in a class
    /// share no position), and deterministic for any thread count.
    pub fn sweep(
        &self,
        vals: &mut [f64],
        v0: &[f64],
        o: &RowOpts,
        classes: &[Vec<usize>],
    ) -> SweepStats {
        let d = self.d;
        let mut st = SweepStats::default();
        for class in classes {
            let out: Vec<(Vec<f64>, RowResult, Work)> = class
                .par_iter()
                .map(|&j| {
                    let mut w = Work::default();
                    let (dl, r) = self.row_delta(j, vals, v0, o, &mut w);
                    (dl, r, w)
                })
                .collect();
            for (&j, (dl, r, w)) in class.iter().zip(out) {
                vals[j * d..(j + 1) * d]
                    .iter_mut()
                    .zip(&dl)
                    .for_each(|(v, x)| *v += x);
                st.add(&r, &w);
            }
        }
        st
    }

    /// Armijo backtracking from delta along a descent direction: the accepted (delta, f, grad,
    /// evaluations), or `Err(trials)` if no step of length >= 2^-LS_MAX gives sufficient (and strict:
    /// a step that leaves F unchanged in floating point is not a decrease) decrease, or the
    /// direction is not a descent direction. A rejected search changes nothing. Near the optimum
    /// this is how the floating-point floor shows: decreases below F's precision cannot be
    /// verified, and the result is `Stalled` with a small gradient norm.
    #[allow(clippy::too_many_arguments)]
    fn backtrack(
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
        'outer: while steps < max_steps {
            if norm(&gr) < tol {
                status = Status::Converged;
                break;
            }
            let dir = hist.direction(&gr);
            let slope: f64 = gr.iter().zip(&dir).map(|(a, b)| a * b).sum();
            if slope.is_nan() || slope >= 0.0 {
                status = Status::Stalled;
                break;
            }
            let mut t = 1.0;
            for _ in 0..LS_MAX {
                let trial: Vec<f64> = vals.iter().zip(&dir).map(|(a, s)| a + t * s).collect();
                let (ft, gt, w) = self.objective(&trial, v0, lambda);
                work.add(&w);
                evals += 1;
                if ft.is_finite() && ft < f && ft <= f + 1e-4 * t * slope {
                    hist.push(sub(&trial, vals), sub(&gt, &gr));
                    vals.copy_from_slice(&trial);
                    f = ft;
                    gr = gt;
                    steps += 1;
                    continue 'outer;
                }
                t *= 0.5;
            }
            status = Status::Stalled;
            break;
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

/// A sweep's totals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SweepStats {
    /// Rows optimised (rows without consumers are not visited).
    pub rows: usize,
    /// Summed decrease of F (each row's decrease is exact for its own part).
    pub decrease: f64,
    pub steps: usize,
    pub evals: usize,
    pub converged: usize,
    pub stalled: usize,
    pub max_steps: usize,
    /// The largest returned row gradient norm.
    pub max_grad_norm: f64,
    pub work: Work,
}

impl SweepStats {
    fn add(&mut self, r: &RowResult, w: &Work) {
        self.rows += 1;
        self.decrease += r.decrease;
        self.steps += r.steps;
        self.evals += r.evals;
        match r.status {
            Status::Converged => self.converged += 1,
            Status::Stalled => self.stalled += 1,
            Status::MaxSteps => self.max_steps += 1,
            Status::Untouched => {}
        }
        self.max_grad_norm = self.max_grad_norm.max(r.grad_norm);
        self.work.add(w);
    }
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
    fn untouched() -> Self {
        RowResult {
            decrease: 0.0,
            steps: 0,
            evals: 0,
            grad_norm: 0.0,
            status: Status::Untouched,
        }
    }
}

/// The L-BFGS two-loop recursion over the last `memory` curvature pairs (pairs with s.y <= 0
/// are skipped, so the implied inverse Hessian stays positive definite).
struct Lbfgs {
    memory: usize,
    s: std::collections::VecDeque<Vec<f64>>,
    y: std::collections::VecDeque<Vec<f64>>,
}

impl Lbfgs {
    fn new(memory: usize) -> Self {
        Lbfgs {
            memory: memory.max(1),
            s: Default::default(),
            y: Default::default(),
        }
    }

    fn push(&mut self, s: Vec<f64>, y: Vec<f64>) {
        if dot(&s, &y) > 1e-12 * norm(&s) * norm(&y) {
            if self.s.len() == self.memory {
                self.s.pop_front();
                self.y.pop_front();
            }
            self.s.push_back(s);
            self.y.push_back(y);
        }
    }

    fn direction(&self, g: &[f64]) -> Vec<f64> {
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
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
