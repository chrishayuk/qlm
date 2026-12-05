//! **Learning attention.** The forward pass and the attention-parameter gradient of the
//! softmax attention fitted in the research layer's attention step (`q-lm/v6/lcurve.py`:
//! `attend`, `states`, `attn_grad`, `loss_grad`), streamed per position with bounded memory.
//!
//! For output position `t` of a sequence `s` the query word is `cur[t]` (START at `t = 0`, or
//! after an END inside a story chunk; otherwise `s[t-1]`), and the candidates are the keys
//! `k = s[j]` for every `j < t - 1` (every earlier word except the current one):
//!
//! ```text
//!   score   s(t, j) = EQ[q]ᵀ M EQ[k] + bb[band] + EQ[q] · qb[band],   band = band(t - 1 - j)
//!   weight  α = softmax over the position's candidates
//!   read    r = Σ α · EMB[k]           (zero when there are no candidates)
//!   state   x = [EMB[q]; r]
//! ```
//!
//! Given the readout's credit `g` (n x d, the loss gradient with respect to each position's
//! read), a = g · EMB[k], ds = α (a - Σ α a), and
//! dM = Σ ds EQ[q] EQ[k]ᵀ, dbb[band] += ds, dqb[band] += ds EQ[q].
//!
//! **Values separate from keys** ([`AttnStep::with_values`]). By default the read's value is
//! the addressing embedding, v(k) = EMB[k]. An optional value table VAL (rows x dv, the same
//! token rows as EMB, any width dv >= 1) replaces it in the read and the gradient only:
//! `read` is r = Σ α VAL[k] (n x dv), and `grad` takes g as n x dv with a = g · VAL[k]. This is
//! the credit for a read whose value is augmented (e.g. [EMB[k]; s T[k] P], an embedding read
//! and an attended static-role read with the same weights), through a frozen readout. `states`
//! is always [EMB[q]; Σ α EMB[k]] (compatibility); `loss` and `loss_grad` are the embedding
//! readout's objective, so they refuse a value table that differs from EMB (the engine does not
//! build the augmented state). Without a value table, or with VAL = EMB, every result is
//! bit-identical to the default.
//!
//! A sentence and a story chunk are the same mechanism; only the query words differ
//! ([`queries`] builds both). The band edges are a list (`(1, 3, 7)` gives 4 bands; any
//! strictly increasing list works), so the parameter vector is
//! `p = [M (q1 x q1), bb (nb), qb (nb x q1)]`, row-major, as in the reference.
//!
//! **Bounded memory.** No per-pair array is built: each position's scores, softmax and read are
//! computed on the fly in a per-group buffer as long as the longest sequence. The gradient
//! recomputes the scores rather than storing α. Per pair, dM needs only a q1-vector
//! (Σ ds EQ[k]); the outer product with EQ[q] is formed once per position.
//!
//! **Deterministic.** Sequences are split into a fixed number of contiguous groups
//! ([`GROUPS`], balanced by work and independent of the thread count). Each group is summed in
//! position order and groups merge in group order, so results are bit-identical across runs
//! and thread counts. Parity with numpy is to a stated tolerance, not bit-identity.

use crate::readout::linear;
use rayon::prelude::*;

/// Fixed number of reduction groups (so results do not depend on the thread count).
pub const GROUPS: usize = 64;

/// Sequences as a flat token array: sequence `i` is `tok[offsets[i]..offsets[i + 1]]`.
#[derive(Clone, Debug)]
pub struct Sequences {
    pub tok: Vec<usize>,
    pub offsets: Vec<usize>,
}

/// The query word of every position: START at a sequence's first position, START after a
/// `reset` token (END inside a story chunk) when given, otherwise the previous token.
/// Sentences (END last, never inside) give the same answer with or without `reset`.
pub fn queries(seqs: &Sequences, start: usize, reset: Option<usize>) -> Vec<usize> {
    let mut cur = Vec::with_capacity(seqs.tok.len());
    for w in seqs.offsets.windows(2) {
        let s = &seqs.tok[w[0]..w[1]];
        for t in 0..s.len() {
            cur.push(match t {
                0 => start,
                _ if Some(s[t - 1]) == reset => start,
                _ => s[t - 1],
            });
        }
    }
    cur
}

/// Distance bands: band(dist) is the first i with dist <= edges[i], else edges.len().
#[derive(Clone, Debug, PartialEq)]
pub struct Bands {
    edges: Vec<usize>,
}

impl Bands {
    pub fn new(edges: Vec<usize>) -> Result<Self, String> {
        if edges.windows(2).any(|w| w[1] <= w[0]) {
            return Err(format!(
                "band edges must be strictly increasing, got {edges:?}"
            ));
        }
        Ok(Bands { edges })
    }

    pub fn edges(&self) -> &[usize] {
        &self.edges
    }

    pub fn count(&self) -> usize {
        self.edges.len() + 1
    }

    pub fn band(&self, dist: usize) -> usize {
        self.edges.partition_point(|&e| e < dist)
    }
}

/// Number of parameters for addressing width `q1` and `nb` bands.
pub fn n_params(q1: usize, nb: usize) -> usize {
    q1 * q1 + nb + nb * q1
}

/// The attention step's data: vocabulary tables, sequences and their query words, the bands.
#[derive(Clone, Debug)]
pub struct AttnStep {
    emb: Vec<f64>, // rows x d
    d: usize,
    eq: Vec<f64>, // rows x q1
    q1: usize,
    rows: usize,
    seqs: Sequences,
    cur: Vec<usize>,
    bands: Bands,
    /// band of each distance 0..max_len
    band_of: Vec<usize>,
    max_len: usize,
    /// Fixed sequence groups [a, b) (by work, not by thread count).
    groups: Vec<(usize, usize)>,
    /// Distinct query words, ascending.
    distinct_queries: Vec<usize>,
    /// The value table (rows x dv), when set ([`AttnStep::with_values`]); else EMB is the value.
    vals: Option<Vec<f64>>,
    dv: usize,
    /// Whether the value table differs from EMB (then `loss` and `loss_grad` refuse).
    vals_differ: bool,
}

/// Per-query-word quantities: EQ[q]ᵀ M (q1) and bb[b] + EQ[q] · qb[b] (nb).
struct QueryTable {
    stride: usize,
    vals: Vec<f64>, // rows x stride (only query words are filled)
}

impl AttnStep {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        emb: Vec<f64>,
        d: usize,
        eq: Vec<f64>,
        q1: usize,
        seqs: Sequences,
        cur: Vec<usize>,
        bands: Bands,
    ) -> Result<Self, String> {
        if d == 0 || q1 == 0 || !emb.len().is_multiple_of(d) || !eq.len().is_multiple_of(q1) {
            return Err("EMB must be rows x d and EQ rows x q1 (d, q1 > 0)".into());
        }
        let rows = emb.len() / d;
        if eq.len() / q1 != rows {
            return Err(format!("EMB has {rows} rows but EQ has {}", eq.len() / q1));
        }
        let (tok, off) = (&seqs.tok, &seqs.offsets);
        if off.first() != Some(&0)
            || *off.last().unwrap() != tok.len()
            || off.windows(2).any(|w| w[1] < w[0])
        {
            return Err("offsets must start at 0, be non-decreasing and end at len(tok)".into());
        }
        if cur.len() != tok.len() {
            return Err("one query word per position: len(cur) must equal len(tok)".into());
        }
        if tok.iter().chain(&cur).any(|&t| t >= rows) {
            return Err("a token or query word is out of the vocabulary's range".into());
        }
        let max_len = off.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let band_of = (0..max_len.max(1)).map(|dist| bands.band(dist)).collect();
        let groups = work_groups(off);
        let mut seen = vec![false; rows];
        cur.iter().for_each(|&q| seen[q] = true);
        let distinct_queries = (0..rows).filter(|&r| seen[r]).collect();
        Ok(AttnStep {
            emb,
            d,
            eq,
            q1,
            rows,
            seqs,
            cur,
            bands,
            band_of,
            max_len,
            groups,
            distinct_queries,
            vals: None,
            dv: d,
            vals_differ: false,
        })
    }

    /// Positions (output rows).
    pub fn n(&self) -> usize {
        self.seqs.tok.len()
    }

    pub fn d(&self) -> usize {
        self.d
    }

    pub fn q1(&self) -> usize {
        self.q1
    }

    pub fn bands(&self) -> &Bands {
        &self.bands
    }

    pub fn n_params(&self) -> usize {
        n_params(self.q1, self.bands.count())
    }

    /// Scored (query, key) pairs: Σ over sequences of (L - 1)(L - 2) / 2.
    pub fn pairs(&self) -> u64 {
        self.seqs
            .offsets
            .windows(2)
            .map(|w| seq_pairs(w[1] - w[0]))
            .sum()
    }

    /// The tokens (targets: position t predicts tok[t]).
    pub fn tokens(&self) -> &[usize] {
        &self.seqs.tok
    }

    /// The query word of every position.
    pub fn cur(&self) -> &[usize] {
        &self.cur
    }

    fn check_p(&self, p: &[f64]) {
        assert_eq!(
            p.len(),
            self.n_params(),
            "p must be [M (q1 x q1), bb (nb), qb (nb x q1)]"
        );
    }

    fn eqv(&self, r: usize) -> &[f64] {
        &self.eq[r * self.q1..(r + 1) * self.q1]
    }

    fn embv(&self, r: usize) -> &[f64] {
        &self.emb[r * self.d..(r + 1) * self.d]
    }

    fn query_table(&self, p: &[f64]) -> QueryTable {
        let (q1, nb) = (self.q1, self.bands.count());
        let (m, rest) = p.split_at(q1 * q1);
        let (bb, qb) = rest.split_at(nb);
        let stride = q1 + nb;
        let mut vals = vec![0.0; self.rows * stride];
        // Disjoint rows: parallel by row with no reduction, so deterministic.
        let filled: Vec<(usize, Vec<f64>)> = self
            .distinct_queries
            .par_iter()
            .map(|&r| {
                let e = self.eqv(r);
                let mut o = vec![0.0; stride];
                for (a, &ea) in e.iter().enumerate() {
                    let mrow = &m[a * q1..(a + 1) * q1];
                    for (oc, &mc) in o[..q1].iter_mut().zip(mrow) {
                        *oc += ea * mc;
                    }
                }
                for b in 0..nb {
                    o[q1 + b] = bb[b] + dot(e, &qb[b * q1..(b + 1) * q1]);
                }
                (r, o)
            })
            .collect();
        for (r, o) in filled {
            vals[r * stride..(r + 1) * stride].copy_from_slice(&o);
        }
        QueryTable { stride, vals }
    }

    /// Scores, then softmax weights in place, for position t of a sequence starting at `o`.
    /// Returns the number of candidates (t - 1, or 0).
    #[inline]
    fn weights(&self, qt: &QueryTable, o: usize, t: usize, buf: &mut [f64]) -> usize {
        let c = t.saturating_sub(1);
        if c == 0 {
            return 0;
        }
        let q1 = self.q1;
        let row = &qt.vals[self.cur[o + t] * qt.stride..][..qt.stride];
        let (qm, bo) = row.split_at(q1);
        let tok = &self.seqs.tok[o..o + c];
        let s = &mut buf[..c];
        let mut mx = f64::NEG_INFINITY;
        for (j, sj) in s.iter_mut().enumerate() {
            let v = dot(qm, self.eqv(tok[j])) + bo[self.band_of[t - 1 - j]];
            *sj = v;
            mx = mx.max(v);
        }
        let mut z = 0.0;
        for sj in s.iter_mut() {
            *sj = (*sj - mx).exp();
            z += *sj;
        }
        for sj in s.iter_mut() {
            *sj /= z;
        }
        c
    }

    /// Position ranges of the groups, and the output split into per-group slices.
    fn split_out<'a>(&self, out: &'a mut [f64], width: usize) -> Vec<&'a mut [f64]> {
        let off = &self.seqs.offsets;
        let mut parts = Vec::with_capacity(self.groups.len());
        let mut rest = out;
        for &(a, b) in &self.groups {
            let (h, t) = rest.split_at_mut((off[b] - off[a]) * width);
            parts.push(h);
            rest = t;
        }
        parts
    }

    /// Forward pass into `out` (n x width): the read of `tab` (rows x tw) at columns
    /// c0..c0 + tw of each row, and, when `with_cur`, EMB[q] at columns 0..d.
    #[allow(clippy::too_many_arguments)]
    fn forward_into(
        &self,
        p: &[f64],
        out: &mut [f64],
        width: usize,
        c0: usize,
        with_cur: bool,
        tab: &[f64],
        tw: usize,
    ) {
        self.check_p(p);
        let qt = self.query_table(p);
        let d = self.d;
        let off = &self.seqs.offsets;
        let parts = self.split_out(out, width);
        parts
            .into_par_iter()
            .zip(self.groups.par_iter())
            .for_each(|(part, &(a, b))| {
                let mut buf = vec![0.0; self.max_len];
                let base = off[a];
                for si in a..b {
                    let o = off[si];
                    for t in 0..off[si + 1] - o {
                        let row = &mut part[(o + t - base) * width..][..width];
                        if with_cur {
                            row[..d].copy_from_slice(self.embv(self.cur[o + t]));
                        }
                        let r = &mut row[c0..c0 + tw];
                        r.iter_mut().for_each(|x| *x = 0.0);
                        let c = self.weights(&qt, o, t, &mut buf);
                        for j in 0..c {
                            let al = buf[j];
                            let k = self.seqs.tok[o + j];
                            for (x, &e) in r.iter_mut().zip(&tab[k * tw..(k + 1) * tw]) {
                                *x += al * e;
                            }
                        }
                    }
                }
            });
    }

    /// The reads (n x dv, row-major): r = Σ α v(k) per position, v = VAL when set, else EMB.
    pub fn read(&self, p: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n() * self.dv];
        self.forward_into(p, &mut out, self.dv, 0, false, self.val_table(), self.dv);
        out
    }

    /// Every position's attention weights α, flattened in position order (position t of a
    /// sequence has t - 1 candidates, the sequence's earlier tokens in order), with each
    /// position's start offset (n + 1 entries, the last the total, [`AttnStep::pairs`]). The same
    /// kernel as the reads, so Σ α v(k) over a position's slice is its read.
    pub fn weights_of(&self, p: &[f64]) -> (Vec<f64>, Vec<usize>) {
        self.check_p(p);
        let qt = self.query_table(p);
        let off = &self.seqs.offsets;
        let mut alpha = Vec::with_capacity(self.pairs() as usize);
        let mut starts = Vec::with_capacity(self.n() + 1);
        let mut buf = vec![0.0; self.max_len];
        for si in 0..off.len() - 1 {
            let o = off[si];
            for t in 0..off[si + 1] - o {
                starts.push(alpha.len());
                let c = self.weights(&qt, o, t, &mut buf);
                alpha.extend_from_slice(&buf[..c]);
            }
        }
        starts.push(alpha.len());
        (alpha, starts)
    }

    /// The readout's states (n x 2d, row-major): [EMB[q]; Σ α EMB[k]] per position. Always
    /// the embedding read, whether or not a value table is set.
    pub fn states(&self, p: &[f64]) -> Vec<f64> {
        let d = self.d;
        let mut out = vec![0.0; self.n() * 2 * d];
        self.forward_into(p, &mut out, 2 * d, d, true, &self.emb, d);
        out
    }

    /// The attention-parameter gradient from the readout's credit `g` (n x dv, row-major: the
    /// loss gradient with respect to each position's read), summed over positions (not
    /// averaged), laid out as `p`. Pair j's credit is a_j = g_pos · v(k_j).
    pub fn grad(&self, p: &[f64], g: &[f64]) -> Vec<f64> {
        self.check_p(p);
        assert_eq!(
            g.len(),
            self.n() * self.dv,
            "g must be n x dv ({} x {})",
            self.n(),
            self.dv
        );
        let qt = self.query_table(p);
        let (d, q1, nb) = (self.dv, self.q1, self.bands.count());
        let tab = self.val_table();
        let np = self.n_params();
        let off = &self.seqs.offsets;
        let parts: Vec<Vec<f64>> = self
            .groups
            .par_iter()
            .map(|&(a, b)| {
                let mut acc = vec![0.0; np];
                let mut buf = vec![0.0; self.max_len];
                let mut av = vec![0.0; self.max_len];
                let mut u = vec![0.0; q1];
                let mut sb = vec![0.0; nb];
                for si in a..b {
                    let o = off[si];
                    for t in 0..off[si + 1] - o {
                        let c = self.weights(&qt, o, t, &mut buf);
                        if c == 0 {
                            continue;
                        }
                        let gp = &g[(o + t) * d..(o + t + 1) * d];
                        let mut abar = 0.0;
                        for j in 0..c {
                            let k = self.seqs.tok[o + j];
                            let aj = dot(gp, &tab[k * d..(k + 1) * d]);
                            av[j] = aj;
                            abar += buf[j] * aj;
                        }
                        u.iter_mut().for_each(|x| *x = 0.0);
                        sb.iter_mut().for_each(|x| *x = 0.0);
                        for j in 0..c {
                            let ds = buf[j] * (av[j] - abar);
                            for (x, &e) in u.iter_mut().zip(self.eqv(self.seqs.tok[o + j])) {
                                *x += ds * e;
                            }
                            sb[self.band_of[t - 1 - j]] += ds;
                        }
                        let eqq = self.eqv(self.cur[o + t]);
                        for (r, &qa) in eqq.iter().enumerate() {
                            for (x, &uc) in acc[r * q1..(r + 1) * q1].iter_mut().zip(&u) {
                                *x += qa * uc;
                            }
                        }
                        let (dbb, dqb) = acc[q1 * q1..].split_at_mut(nb);
                        for bi in 0..nb {
                            dbb[bi] += sb[bi];
                            for (x, &qa) in dqb[bi * q1..(bi + 1) * q1].iter_mut().zip(eqq) {
                                *x += sb[bi] * qa;
                            }
                        }
                    }
                }
                acc
            })
            .collect();
        let mut out = vec![0.0; np];
        for part in parts {
            for (x, y) in out.iter_mut().zip(&part) {
                *x += y;
            }
        }
        out
    }

    fn targets_check(&self, w: &[f64], v: usize) {
        assert!(
            !self.vals_differ,
            "loss and loss_grad are the embedding readout's objective; they refuse a value table \
             that differs from EMB (compose read, the readout's credit and grad instead)"
        );
        assert_eq!(w.len(), (2 * self.d + 1) * v, "W must be (2d + 1) x V");
        assert!(
            self.seqs.tok.iter().all(|&t| t < v),
            "a target is out of the readout's range"
        );
    }

    /// The attention step's objective with the readout W ((2d + 1) x v) fixed: the mean
    /// negative log-likelihood (nats) of each position's token under softmax(x W).
    /// Refuses (panics) when a value table that differs from EMB is set.
    pub fn loss(&self, p: &[f64], w: &[f64], v: usize) -> f64 {
        self.targets_check(w, v);
        let x = self.states(p);
        linear::nll(&x, &self.seqs.tok, 2 * self.d, w, v)
    }

    /// The objective and its gradient with respect to p (mean over positions), as the
    /// reference's `loss_grad`: forward, the readout's credit to the read
    /// (`linear::nll_grad_input`), then [`AttnStep::grad`].
    /// Refuses (panics) when a value table that differs from EMB is set.
    pub fn loss_grad(&self, p: &[f64], w: &[f64], v: usize) -> (f64, Vec<f64>) {
        self.targets_check(w, v);
        let d = self.d;
        let x = self.states(p);
        let (f, g) = linear::nll_grad_input(&x, &self.seqs.tok, 2 * d, w, v, d, 2 * d);
        drop(x);
        (f, self.grad(p, &g))
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn seq_pairs(l: usize) -> u64 {
    let l = l as u64;
    if l < 2 {
        0
    } else {
        (l - 1) * (l - 2) / 2
    }
}

/// Up to GROUPS contiguous sequence ranges with roughly equal work (positions + pairs). Depends
/// only on the sequence lengths, never on the thread count.
fn work_groups(off: &[usize]) -> Vec<(usize, usize)> {
    let ns = off.len() - 1;
    let work: Vec<u64> = off
        .windows(2)
        .map(|w| (w[1] - w[0]) as u64 + seq_pairs(w[1] - w[0]))
        .collect();
    let total: u64 = work.iter().sum();
    let mut groups = Vec::new();
    let (mut a, mut cum) = (0, 0u64);
    for (i, &wk) in work.iter().enumerate() {
        cum += wk;
        let k = groups.len() as u64 + 1;
        if i + 1 == ns || cum * GROUPS as u64 >= k * total.max(1) {
            groups.push((a, i + 1));
            a = i + 1;
        }
    }
    groups
}

mod value_table;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod value_table_tests;
