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
//!   [`ReadGraph::row_apply`] with [`Method::Newton`] (damped Newton, the local correctness reference; Hessian
//!   O(C d^2 V1), formed only at accepted points) and [`Method::Lbfgs`] (loss and gradient
//!   only, O(C d V1) per evaluation). Consumer logits are cached in bounded chunks; every
//!   evaluation aggregates over every chunk, so chunking bounds memory without changing the
//!   algorithm. Line searches reject steps without sufficient decrease.
//! - [`ReadGraph::joint_lbfgs`]: L-BFGS over the whole table, the global reference.
//! - [`Work`]: the computational work spent (positions visited, d x V products, V-length updates).
//!
//! The memory (F3) makes the objective non-convex in V; it is refused here.
//!
//! Layout: this module builds the graph and evaluates logits; `objective` (F, its gradient and
//! the joint L-BFGS reference), `row` (the row optimisers and line search), `sweep` (colour
//! classes and parallel sweeps). Shared searches and directions live in `qlm_wgraph::descent`.

mod objective;

mod row;
mod sweep;

pub use row::{Method, RowOpts, RowResult, Status, CONSUMER_BLOCK, LS_MAX};
pub use sweep::SweepStats;

use crate::model::Model;
use crate::route::Policy;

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
        // the objective covers the state [current; read] and nothing else
        if !m.single_read() || !m.roles.is_empty() {
            return Err("ReadGraph covers one head over one value table: no role blocks, further heads, contextual values, story read or interaction block".into());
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
        for seq in seqs {
            policy.validate_positions(seq.len())?;
        }
        let mut fixed_read = Vec::new();
        let (mut fwd_ptr, mut fwd_tok, mut fwd_val, mut y, mut cur) =
            (vec![0], Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for s in seqs {
            m.walk_prefix(s, s.len(), policy, false, |t, session, route| {
                let mut acc: Vec<(u32, f64)> = Vec::new();
                if fixed {
                    let tg = session.token_graph().expect("batch graph");
                    fixed_read.extend(
                        tg.read(&tg.graph_ref(), crate::token_graph::Table::Values, route)
                            .map_err(|e| format!("fixed value: {e:?}"))?,
                    );
                }
                session.with_reads(|prefix| {
                    for sl in route {
                        let tok = map[prefix.word(sl.node, m.start())] as u32;
                        match acc.iter_mut().find(|(k, _)| *k == tok) {
                            Some(e) => e.1 += sl.weight,
                            None => acc.push((tok, sl.weight)),
                        }
                    }
                    cur.push(prefix.word(crate::route::current_node(t), m.start()) as u32);
                });
                acc.sort_by_key(|e| e.0);
                for (k, a) in acc {
                    fwd_tok.push(k);
                    fwd_val.push(a);
                }
                fwd_ptr.push(fwd_tok.len());
                y.push(s[t] as u32);
                Ok(None)
            })?;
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
}
