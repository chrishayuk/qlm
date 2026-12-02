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

    /// Forward pass into `out` (n x width): the read at columns c0..c0 + d of each row, and,
    /// when `with_cur`, EMB[q] at columns 0..d.
    fn forward_into(&self, p: &[f64], out: &mut [f64], width: usize, c0: usize, with_cur: bool) {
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
                        let r = &mut row[c0..c0 + d];
                        r.iter_mut().for_each(|x| *x = 0.0);
                        let c = self.weights(&qt, o, t, &mut buf);
                        for j in 0..c {
                            let al = buf[j];
                            for (x, &e) in r.iter_mut().zip(self.embv(self.seqs.tok[o + j])) {
                                *x += al * e;
                            }
                        }
                    }
                }
            });
    }

    /// The reads (n x d, row-major): r = Σ α EMB[k] per position.
    pub fn read(&self, p: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n() * self.d];
        self.forward_into(p, &mut out, self.d, 0, false);
        out
    }

    /// The readout's states (n x 2d, row-major): [EMB[q]; r] per position.
    pub fn states(&self, p: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n() * 2 * self.d];
        self.forward_into(p, &mut out, 2 * self.d, self.d, true);
        out
    }

    /// The attention-parameter gradient from the readout's credit `g` (n x d, row-major),
    /// summed over positions (not averaged), laid out as `p`.
    pub fn grad(&self, p: &[f64], g: &[f64]) -> Vec<f64> {
        self.check_p(p);
        assert_eq!(g.len(), self.n() * self.d, "g must be n x d");
        let qt = self.query_table(p);
        let (d, q1, nb) = (self.d, self.q1, self.bands.count());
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
                            let aj = dot(gp, self.embv(self.seqs.tok[o + j]));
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
        assert_eq!(w.len(), (2 * self.d + 1) * v, "W must be (2d + 1) x V");
        assert!(
            self.seqs.tok.iter().all(|&t| t < v),
            "a target is out of the readout's range"
        );
    }

    /// The attention step's objective with the readout W ((2d + 1) x v) fixed: the mean
    /// negative log-likelihood (nats) of each position's token under softmax(x W).
    pub fn loss(&self, p: &[f64], w: &[f64], v: usize) -> f64 {
        self.targets_check(w, v);
        let x = self.states(p);
        linear::nll(&x, &self.seqs.tok, 2 * self.d, w, v)
    }

    /// The objective and its gradient with respect to p (mean over positions), as the
    /// reference's `loss_grad`: forward, the readout's credit to the read
    /// (`linear::nll_grad_input`), then [`AttnStep::grad`].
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

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    /// Random vocabulary (words, END = zero row, START), addressing vectors with a final 1.
    fn vocab(words: usize, d: usize, dq: usize, seed: &mut u64) -> (Vec<f64>, Vec<f64>) {
        let rows = words + 2;
        let mut emb: Vec<f64> = (0..rows * d).map(|_| lcg(seed)).collect();
        emb[words * d..(words + 1) * d]
            .iter_mut()
            .for_each(|x| *x = 0.0);
        let mut eq = Vec::with_capacity(rows * (dq + 1));
        for r in 0..rows {
            let h = &emb[r * d..r * d + dq];
            let nrm = h.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            eq.extend(h.iter().map(|x| x / nrm));
            eq.push(1.0);
        }
        (emb, eq)
    }

    /// Sentences of the given lengths (END last) from `words` word ids.
    fn sentences(lens: &[usize], words: usize, seed: &mut u64) -> Sequences {
        let mut tok = Vec::new();
        let mut offsets = vec![0];
        for &l in lens {
            for t in 0..l {
                tok.push(if t + 1 == l {
                    words
                } else {
                    ((lcg(seed) + 0.5) * words as f64) as usize % words
                });
            }
            offsets.push(tok.len());
        }
        Sequences { tok, offsets }
    }

    /// The reference, pair by pair as lcurve.py's `pairs`/`attend`/`attn_grad`.
    struct Naive {
        pos: Vec<usize>,
        q: Vec<usize>,
        k: Vec<usize>,
        b: Vec<usize>,
    }

    fn naive_pairs(st: &AttnStep) -> Naive {
        let mut nv = Naive {
            pos: vec![],
            q: vec![],
            k: vec![],
            b: vec![],
        };
        let off = &st.seqs.offsets;
        for si in 0..off.len() - 1 {
            let o = off[si];
            for t in 0..off[si + 1] - o {
                for j in 0..t.saturating_sub(1) {
                    nv.pos.push(o + t);
                    nv.q.push(st.cur[o + t]);
                    nv.k.push(st.seqs.tok[o + j]);
                    nv.b.push(st.bands.band(t - 1 - j));
                }
            }
        }
        nv
    }

    fn naive_attend(st: &AttnStep, nv: &Naive, p: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (q1, d, nb, n) = (st.q1, st.d, st.bands.count(), st.n());
        let m = &p[..q1 * q1];
        let bb = &p[q1 * q1..q1 * q1 + nb];
        let qb = &p[q1 * q1 + nb..];
        let s: Vec<f64> = (0..nv.pos.len())
            .map(|i| {
                let (eq, ek) = (st.eqv(nv.q[i]), st.eqv(nv.k[i]));
                let mut v = 0.0;
                for a in 0..q1 {
                    for c in 0..q1 {
                        v += eq[a] * m[a * q1 + c] * ek[c];
                    }
                }
                v + bb[nv.b[i]] + dot(eq, &qb[nv.b[i] * q1..(nv.b[i] + 1) * q1])
            })
            .collect();
        let mut mx = vec![f64::NEG_INFINITY; n];
        for i in 0..s.len() {
            mx[nv.pos[i]] = mx[nv.pos[i]].max(s[i]);
        }
        let mut z = vec![0.0; n];
        for i in 0..s.len() {
            z[nv.pos[i]] += (s[i] - mx[nv.pos[i]]).exp();
        }
        let al: Vec<f64> = (0..s.len())
            .map(|i| (s[i] - mx[nv.pos[i]]).exp() / z[nv.pos[i]])
            .collect();
        let mut r = vec![0.0; n * d];
        for i in 0..s.len() {
            for c in 0..d {
                r[nv.pos[i] * d + c] += al[i] * st.embv(nv.k[i])[c];
            }
        }
        (al, r)
    }

    fn naive_grad(st: &AttnStep, nv: &Naive, al: &[f64], g: &[f64]) -> Vec<f64> {
        let (q1, d, nb, n) = (st.q1, st.d, st.bands.count(), st.n());
        let a: Vec<f64> = (0..al.len())
            .map(|i| dot(&g[nv.pos[i] * d..(nv.pos[i] + 1) * d], st.embv(nv.k[i])))
            .collect();
        let mut abar = vec![0.0; n];
        for i in 0..al.len() {
            abar[nv.pos[i]] += al[i] * a[i];
        }
        let mut out = vec![0.0; n_params(q1, nb)];
        for i in 0..al.len() {
            let ds = al[i] * (a[i] - abar[nv.pos[i]]);
            let (eq, ek) = (st.eqv(nv.q[i]), st.eqv(nv.k[i]));
            for x in 0..q1 {
                for y in 0..q1 {
                    out[x * q1 + y] += ds * eq[x] * ek[y];
                }
            }
            out[q1 * q1 + nv.b[i]] += ds;
            for x in 0..q1 {
                out[q1 * q1 + nb + nv.b[i] * q1 + x] += ds * eq[x];
            }
        }
        out
    }

    struct Case {
        st: AttnStep,
        p: Vec<f64>,
        g: Vec<f64>,
        words: usize,
    }

    fn case(lens: &[usize], edges: Vec<usize>, story: bool, seed: u64) -> Case {
        let mut s = seed;
        let (words, d, dq) = (23, 7, 4);
        let (emb, eq) = vocab(words, d, dq, &mut s);
        let mut seqs = sentences(lens, words, &mut s);
        if story {
            // chunks spanning several sentences: concatenate pairs of sentences
            let off = &seqs.offsets;
            let mut o2: Vec<usize> = off.iter().step_by(2).cloned().collect();
            if *o2.last().unwrap() != seqs.tok.len() {
                o2.push(seqs.tok.len());
            }
            seqs.offsets = o2;
        }
        let cur = queries(&seqs, words + 1, story.then_some(words));
        let st = AttnStep::new(emb, d, eq, dq + 1, seqs, cur, Bands::new(edges).unwrap()).unwrap();
        let p: Vec<f64> = (0..st.n_params()).map(|_| 2.0 * lcg(&mut s)).collect();
        let g: Vec<f64> = (0..st.n() * d).map(|_| lcg(&mut s)).collect();
        Case { st, p, g, words }
    }

    fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1.0);
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol * scale, "{what}[{i}]: {x} vs {y}");
        }
    }

    const LENS: [usize; 12] = [1, 2, 3, 9, 14, 5, 22, 2, 0, 17, 8, 30];

    fn check_against_naive(c: &Case) {
        let nv = naive_pairs(&c.st);
        assert_eq!(nv.pos.len() as u64, c.st.pairs());
        let (al, r) = naive_attend(&c.st, &nv, &c.p);
        assert_close(&c.st.read(&c.p), &r, 1e-13, "read");
        let x = c.st.states(&c.p);
        let d = c.st.d;
        for i in 0..c.st.n() {
            assert_eq!(&x[i * 2 * d..i * 2 * d + d], c.st.embv(c.st.cur[i]));
        }
        assert_close(
            &c.st.grad(&c.p, &c.g),
            &naive_grad(&c.st, &nv, &al, &c.g),
            1e-13,
            "grad",
        );
    }

    #[test]
    fn matches_naive_sentences() {
        check_against_naive(&case(&LENS, vec![1, 3, 7], false, 3));
    }

    #[test]
    fn matches_naive_many_bands_and_story_chunks() {
        let lens: Vec<usize> = (0..40).map(|i| 3 + (i * 7) % 29).collect();
        let c = case(&lens, vec![1, 3, 7, 15, 31, 63], true, 5);
        assert_eq!(c.st.n_params(), 25 + 7 + 7 * 5);
        assert!(c.st.seqs.offsets.windows(2).any(|w| w[1] - w[0] > 32));
        check_against_naive(&c);
    }

    #[test]
    fn bands_and_queries() {
        let b = Bands::new(vec![1, 3, 7]).unwrap();
        let got: Vec<usize> = (0..10).map(|x| b.band(x)).collect();
        assert_eq!(got, vec![0, 0, 1, 1, 2, 2, 2, 2, 3, 3]);
        assert!(Bands::new(vec![3, 3]).is_err());
        assert_eq!(Bands::new(vec![]).unwrap().band(5), 0);
        // a story chunk: [a b END c END d]; END = 9, START = 10
        let seqs = Sequences {
            tok: vec![1, 2, 9, 3, 9, 4],
            offsets: vec![0, 6],
        };
        assert_eq!(queries(&seqs, 10, Some(9)), vec![10, 1, 2, 10, 3, 10]);
        assert_eq!(queries(&seqs, 10, None), vec![10, 1, 2, 9, 3, 9]);
    }

    #[test]
    fn end_resets_query_but_keeps_candidates() {
        let c = case(&[4, 5], vec![1, 3, 7], true, 9);
        // one chunk of 9 tokens with END at index 3: position 4's query is START (not END),
        // and its candidates are tokens 0..3 (the END itself, at t - 1, is excluded, as the
        // current word always is); later positions still see the END and the first sentence.
        assert_eq!(c.st.seqs.offsets, vec![0, 9]);
        assert_eq!(c.st.cur[4], c.words + 1);
        assert_eq!(c.st.cur[3], c.st.seqs.tok[2]);
        check_against_naive(&c);
    }

    #[test]
    fn empty_candidate_positions_read_zero_and_have_no_gradient() {
        // sequences of length 0, 1 and 2: no position has a candidate
        let c = case(&[1, 2, 0, 2, 1], vec![1, 3, 7], false, 13);
        assert_eq!(c.st.pairs(), 0);
        assert!(c.st.read(&c.p).iter().all(|&x| x == 0.0));
        assert!(c.st.grad(&c.p, &c.g).iter().all(|&x| x == 0.0));
        // and in a longer sentence, positions 0 and 1 read zero
        let c = case(&[6], vec![1, 3, 7], false, 13);
        let r = c.st.read(&c.p);
        assert!(r[..2 * c.st.d].iter().all(|&x| x == 0.0));
        assert!(r[2 * c.st.d..3 * c.st.d].iter().any(|&x| x != 0.0));
    }

    /// f(p) = Σ g · read(p) is linear in the read, so its gradient is grad(p, g).
    fn check_finite_differences(c: &Case) {
        let f = |p: &[f64]| dot(&c.g, &c.st.read(p));
        let gr = c.st.grad(&c.p, &c.g);
        let (q1, nb) = (c.st.q1, c.st.bands.count());
        let groups = [
            ("M", 0, q1 * q1),
            ("bb", q1 * q1, q1 * q1 + nb),
            ("qb", q1 * q1 + nb, n_params(q1, nb)),
        ];
        let h = 1e-6;
        for (name, lo, hi) in groups {
            for i in lo..hi {
                let mut pp = c.p.clone();
                pp[i] += h;
                let mut pm = c.p.clone();
                pm[i] -= h;
                let fd = (f(&pp) - f(&pm)) / (2.0 * h);
                assert!(
                    (fd - gr[i]).abs() < 1e-7 * (1.0 + gr[i].abs()),
                    "{name}[{}]: fd {fd} vs {}",
                    i - lo,
                    gr[i]
                );
            }
        }
    }

    #[test]
    fn finite_differences_every_parameter() {
        check_finite_differences(&case(&LENS, vec![1, 3, 7], false, 17));
        let lens: Vec<usize> = (0..10).map(|i| 4 + (i * 11) % 23).collect();
        check_finite_differences(&case(&lens, vec![1, 3, 7, 15, 31, 63], true, 19));
    }

    #[test]
    fn loss_grad_matches_composition_and_finite_differences() {
        let c = case(&LENS, vec![1, 3, 7], false, 29);
        let d = c.st.d;
        let v = c.words + 1;
        let mut s = 31u64;
        let w: Vec<f64> = (0..(2 * d + 1) * v).map(|_| lcg(&mut s)).collect();
        let (f, gr) = c.st.loss_grad(&c.p, &w, v);
        let x = c.st.states(&c.p);
        let (f0, g0) = linear::nll_grad_input(&x, &c.st.seqs.tok, 2 * d, &w, v, d, 2 * d);
        assert_eq!(f, f0);
        assert_eq!(gr, c.st.grad(&c.p, &g0));
        assert_eq!(
            c.st.loss(&c.p, &w, v),
            linear::nll(&x, &c.st.seqs.tok, 2 * d, &w, v)
        );
        let h = 1e-6;
        for i in [0, 7, 24, 25, 28, 29, 40, c.st.n_params() - 1] {
            let mut pp = c.p.clone();
            pp[i] += h;
            let mut pm = c.p.clone();
            pm[i] -= h;
            let fd = (c.st.loss(&pp, &w, v) - c.st.loss(&pm, &w, v)) / (2.0 * h);
            assert!((fd - gr[i]).abs() < 1e-8, "p[{i}]: fd {fd} vs {}", gr[i]);
        }
    }

    #[test]
    fn deterministic_across_thread_counts() {
        // enough sequences for every group to be used
        let lens: Vec<usize> = (0..300).map(|i| 1 + (i * 13) % 40).collect();
        let c = case(&lens, vec![1, 3, 7], true, 37);
        assert!(c.st.groups.len() > 32);
        let run = |k: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .unwrap();
            pool.install(|| (c.st.states(&c.p), c.st.grad(&c.p, &c.g)))
        };
        let (x1, g1) = run(1);
        let (x4, g4) = run(4);
        let (x7, g7) = run(7);
        assert!(x1
            .iter()
            .zip(&x4)
            .chain(x1.iter().zip(&x7))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(g1
            .iter()
            .zip(&g4)
            .chain(g1.iter().zip(&g7))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn rejects_bad_input() {
        let mut s = 1u64;
        let (emb, eq) = vocab(5, 3, 2, &mut s);
        let b = || Bands::new(vec![1, 3, 7]).unwrap();
        let seqs = |off: Vec<usize>| Sequences {
            tok: vec![1, 2, 3],
            offsets: off,
        };
        assert!(AttnStep::new(
            emb.clone(),
            3,
            eq.clone(),
            3,
            seqs(vec![0, 2]),
            vec![6, 1, 2],
            b()
        )
        .is_err());
        assert!(AttnStep::new(
            emb.clone(),
            3,
            eq.clone(),
            3,
            seqs(vec![0, 3]),
            vec![6, 1],
            b()
        )
        .is_err());
        assert!(AttnStep::new(
            emb.clone(),
            3,
            eq.clone(),
            3,
            seqs(vec![0, 3]),
            vec![7, 1, 2],
            b()
        )
        .is_err());
        assert!(AttnStep::new(
            emb.clone(),
            3,
            eq[3..].to_vec(),
            3,
            seqs(vec![0, 3]),
            vec![6, 1, 2],
            b()
        )
        .is_err());
        assert!(AttnStep::new(emb, 3, eq, 3, seqs(vec![0, 1, 3]), vec![6, 1, 6], b()).is_ok());
    }
}
