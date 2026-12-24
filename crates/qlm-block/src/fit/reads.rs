//! **Read-parameter credit** ([`crate::heads`]): the gradient of a loss with respect to every
//! parameter of what reads return, from the credit dL/dr each position's read receives.
//!
//! With addressing, routes and first-pass states fixed, every read is linear in the value
//! tables and context maps:
//!
//! ```text
//!   r_t = Σ a_j V[tok_j] + (Σ a_j s(j)) U + Σ_h [ Σ b_j V_h[tok_j] + (Σ b_j s(j)) U_h ]
//! ```
//!
//! so for credit g_t: dV[tok_j] += a_j g_t, dU += (Σ a_j s(j)) ⊗ g_t, and the same per head.
//! The credit itself comes from the frozen readout (e.g. the chain rule across one frozen stage:
//! `linear_nll_grad_input`). This is the value half of cooperative value/readout fitting; the
//! readout half is the readout fit. Deterministic: per-sentence parts are summed in sentence order.

use crate::heads::first_pass_read;
use crate::model::Model;
use crate::route::{Policy, Route};
use rayon::prelude::*;

/// Gradients of the read parameters, in the model's layout: the primary value table (rows x d;
/// the value table reads use, `values/1` or the embedding), the primary context map (din x d,
/// if any), and per further head its value table and context map.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadGrads {
    pub values: Vec<f64>,
    pub context: Option<Vec<f64>>,
    pub heads: Vec<(Vec<f64>, Option<Vec<f64>>)>,
}

/// Read-parameter credit is summed over at most this many parts. Parts are fixed ranges of
/// sentences that depend only on the number of sentences, never on the thread count, so sums are
/// deterministic; and memory stays bounded by PARTS full-size gradients (one per sentence was
/// one per sentence, gigabytes for large vocabularies).
pub(crate) const PARTS: usize = 32;

/// The fixed parts of items `0..n`: at most PARTS contiguous ranges, set by `n` alone.
pub(crate) fn part_ranges(n: usize) -> Vec<std::ops::Range<usize>> {
    let size = n.div_ceil(PARTS).max(1);
    (0..n)
        .step_by(size)
        .map(|lo| lo..(lo + size).min(n))
        .collect()
}

/// Sums `f(i, out)` over items `0..n` in PARTS fixed contiguous parts, in order.
pub(crate) fn sum_parts<F>(m: &Model, n: usize, f: F) -> Result<ReadGrads, String>
where
    F: Fn(usize, &mut ReadGrads) -> Result<(), String> + Sync,
{
    let parts: Vec<Result<ReadGrads, String>> = part_ranges(n)
        .into_par_iter()
        .map(|range| {
            let mut out = ReadGrads::zeros(m);
            for i in range {
                f(i, &mut out)?;
            }
            Ok(out)
        })
        .collect();
    let mut total = ReadGrads::zeros(m);
    for part in parts {
        total.add(&part?);
    }
    Ok(total)
}

impl ReadGrads {
    pub(crate) fn zeros(m: &Model) -> Self {
        let (rows, d, din) = (m.embed.rows(), m.d(), m.first_pass_width());
        ReadGrads {
            values: vec![0.0; rows * d],
            context: m.context.as_ref().map(|_| vec![0.0; din * d]),
            heads: m
                .heads
                .iter()
                .map(|h| {
                    (
                        vec![0.0; rows * d],
                        h.context.as_ref().map(|_| vec![0.0; din * d]),
                    )
                })
                .collect(),
        }
    }

    pub(crate) fn add(&mut self, o: &ReadGrads) {
        let add = |a: &mut Vec<f64>, b: &Vec<f64>| a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        add(&mut self.values, &o.values);
        if let (Some(a), Some(b)) = (&mut self.context, &o.context) {
            add(a, b);
        }
        for ((av, ac), (bv, bc)) in self.heads.iter_mut().zip(&o.heads) {
            add(av, bv);
            if let (Some(a), Some(b)) = (ac, bc) {
                add(a, b);
            }
        }
    }

    /// Adds one position's credit `g` through its routes (`routes[0]` the primary, then each
    /// further head's) and the sentence's first-pass states.
    pub(crate) fn scatter(
        &mut self,
        m: &Model,
        word: impl Fn(usize) -> usize,
        routes: &[Route],
        first: &[Vec<f64>],
        g: &[f64],
    ) {
        let din = m.first_pass_width();
        let aggs: Vec<Option<Vec<f64>>> =
            if self.context.is_some() || self.heads.iter().any(|(_, c)| c.is_some()) {
                routes
                    .iter()
                    .map(|r| first_pass_read(r, first, din))
                    .collect()
            } else {
                vec![None; routes.len()]
            };
        self.scatter_with(m, word, routes, &aggs, g);
    }

    /// As `scatter`, with each route's first-pass read already computed (`aggs[k]` for
    /// `routes[k]`; [`first_pass_read`]); context credit is the outer product `acc ⊗ g`.
    pub(crate) fn scatter_with(
        &mut self,
        m: &Model,
        word: impl Fn(usize) -> usize,
        routes: &[Route],
        aggs: &[Option<Vec<f64>>],
        g: &[f64],
    ) {
        let d = m.d();
        scatter_values(&word, &routes[0], g, d, &mut self.values);
        if let (Some(c), Some(acc)) = (&mut self.context, &aggs[0]) {
            outer(acc, g, d, c);
        }
        for (((hv, hc), hr), acc) in self.heads.iter_mut().zip(&routes[1..]).zip(&aggs[1..]) {
            scatter_values(&word, hr, g, d, hv);
            if let (Some(c), Some(acc)) = (hc, acc) {
                outer(acc, g, d, c);
            }
        }
    }
}

fn scatter_values(
    word: impl Fn(usize) -> usize,
    route: &Route,
    g: &[f64],
    d: usize,
    out: &mut [f64],
) {
    for s in route {
        let tok = word(s.node);
        out[tok * d..(tok + 1) * d]
            .iter_mut()
            .zip(g)
            .for_each(|(o, x)| *o += s.weight * x);
    }
}

fn outer(acc: &[f64], g: &[f64], d: usize, out: &mut [f64]) {
    for (i, &a) in acc.iter().enumerate() {
        if a != 0.0 {
            out[i * d..(i + 1) * d]
                .iter_mut()
                .zip(g)
                .for_each(|(o, gk)| *o += a * gk);
        }
    }
}

impl Model {
    /// The first-pass states and primary routes of a sentence under the threshold policy, as
    /// execution computes them (empty first-pass states for single-read models).
    pub fn first_pass(&self, seq: &[usize]) -> (Vec<Route>, Vec<Vec<f64>>) {
        let mut routes = Vec::new();
        let mut first = Vec::new();
        self.walk_prefix(seq, seq.len(), &Policy::Threshold, false, |_, s, route| {
            routes.push(route.clone());
            if !self.second_pass() {
                return Ok(None);
            }
            let p = s.position(route, true, None);
            first.push(p.first.clone());
            Ok(Some(p.first))
        })
        .expect("invalid first pass");
        (routes, first)
    }

    /// Gradients of the read parameters from read credit `g` (positions x d, the sentences'
    /// positions concatenated in order), under the threshold policy.
    pub fn read_grads(&self, seqs: &[Vec<usize>], g: &[f64]) -> Result<ReadGrads, String> {
        let d = self.d();
        let n: usize = seqs.iter().map(Vec::len).sum();
        if g.len() != n * d {
            return Err(format!(
                "credit has {} entries, {n} positions x d {d} need {}",
                g.len(),
                n * d
            ));
        }
        if let Some(i) = g.iter().position(|x| !x.is_finite()) {
            return Err(format!("credit entry {i} is not finite"));
        }
        if !self.arm.attention {
            return Err("a model without attention has no reads".into());
        }
        if seqs.iter().flatten().any(|&tok| tok > self.v) {
            return Err("token out of range".into());
        }
        let mut offs = Vec::with_capacity(seqs.len());
        let mut o = 0;
        for s in seqs {
            offs.push(o);
            o += s.len();
        }
        sum_parts(self, seqs.len(), |i, out| {
            let (seq, off) = (&seqs[i], offs[i]);
            let mut first = Vec::new();
            self.walk_prefix(seq, seq.len(), &Policy::Threshold, false, |t, s, route| {
                let gt = &g[(off + t) * d..(off + t + 1) * d];
                if !self.second_pass() {
                    s.with_reads(|reads| {
                        out.scatter(
                            self,
                            |i| reads.word(i, self.start()),
                            std::slice::from_ref(route),
                            &first,
                            gt,
                        )
                    });
                    return Ok(None);
                }
                let (rs, row) = s.fit_routes(route);
                first.push(row.first.clone());
                s.with_reads(|reads| {
                    out.scatter(self, |i| reads.word(i, self.start()), &rs, &first, gt)
                });
                Ok(Some(row.first))
            })
        })
    }
}
