//! **Story-read credit** ([`crate::story::StoryRead`]): the reads of every position of a corpus
//! of stories, and the gradient of a loss with respect to the value table and the addressing
//! (`Q`, `K`), from the credit dL/dr each position's read receives.
//!
//! ```text
//!   b_j = softmax_j(q · k_j + s1(t) · U[:, d_j] + beta[d_j]),  q = s1(t) Q,  k_j = e(w_j) K
//!   r_t = Σ_d acc_d (I + M_d),  acc_d = Σ_{j at d} b_j VP[w_j]
//!   h_d = g_t (I + M_d)ᵀ                               (the credit taken back through the map)
//!   dVP[w_j] += b_j h_{d_j}           dM_d += acc_d ⊗ g_t
//!   a_j = h_{d_j} · VP[w_j],  ds_j = b_j (a_j - Σ_i b_i a_i)   (the softmax's credit to each score)
//!   dQ += s1(t) ⊗ Σ_j ds_j k_j        dK += Σ_j e(w_j) ⊗ ds_j q
//!   dU[:, d] += s1(t) Σ_{j at d} ds_j  dbeta[d] += Σ_{j at d} ds_j
//! ```
//!
//! Without distance parts M, U and beta are absent (and h_d = g_t).
//!
//! The credit `g` is the frozen readout's input gradient on the read columns, plus anything
//! downstream that reads them (the interaction block's state credit,
//! [`crate::fit::interact`]). The first-pass states are [`Model::first_pass_states`]; a
//! sentence's candidates are fixed by the corpus ([`StoryCandidates`]), so they are computed
//! once and reused across evaluations, as a read plan's routes are.
//!
//! Deterministic: sentences are summed in [`super::reads`]'s fixed parts, in order.

use super::reads::part_ranges;
use crate::embed::Embeddings;
use crate::model::Model;
use crate::route::Policy;
use crate::story::{StoryContext, StoryRead};
use rayon::prelude::*;

/// Per sentence of a corpus, the words its positions read: those of the up to `window`
/// preceding sentences of the same story, with their distances.
#[derive(Clone, Debug, PartialEq)]
pub struct StoryCandidates {
    /// Per sentence: its first position and its length.
    spans: Vec<(usize, usize)>,
    /// Per sentence: its candidates' range in `toks` / `dist`.
    ranges: Vec<(usize, usize)>,
    toks: Vec<usize>,
    dist: Vec<usize>,
    positions: usize,
}

impl StoryCandidates {
    /// The candidates of `seqs` (sentences in corpus order, END last or absent) with story ids
    /// `story` (one per sentence; a story's sentences are consecutive): for each sentence, the
    /// words below `end` of the preceding `window` sentences of its story, oldest first.
    pub fn of(
        seqs: &[Vec<usize>],
        story: &[usize],
        window: usize,
        end: usize,
    ) -> Result<Self, String> {
        if story.len() != seqs.len() {
            return Err(format!(
                "{} story ids for {} sentences",
                story.len(),
                seqs.len()
            ));
        }
        if window == 0 {
            return Err("the window is at least one sentence".into());
        }
        let (mut spans, mut ranges) = (Vec::new(), Vec::new());
        let (mut toks, mut dist, mut at) = (Vec::new(), Vec::new(), 0);
        for (i, s) in seqs.iter().enumerate() {
            let lo = toks.len();
            let first = (0..i)
                .rev()
                .take(window)
                .take_while(|&j| story[j] == story[i])
                .last()
                .unwrap_or(i);
            for j in first..i {
                for &w in seqs[j].iter().filter(|&&w| w < end) {
                    toks.push(w);
                    dist.push(i - j);
                }
            }
            ranges.push((lo, toks.len()));
            spans.push((at, s.len()));
            at += s.len();
        }
        Ok(StoryCandidates {
            spans,
            ranges,
            toks,
            dist,
            positions: at,
        })
    }

    pub fn positions(&self) -> usize {
        self.positions
    }
    pub fn sentences(&self) -> usize {
        self.spans.len()
    }
    /// Candidate words over all sentences (a sentence's are shared by its positions).
    pub fn candidates(&self) -> usize {
        self.toks.len()
    }

    /// Sentence i's candidates as a context (`None` without any).
    fn context(&self, read: &StoryRead, embed: &Embeddings, i: usize) -> Option<StoryContext> {
        let (lo, hi) = self.ranges[i];
        (lo < hi).then(|| StoryContext {
            toks: self.toks[lo..hi].to_vec(),
            dist: self.dist[lo..hi].to_vec(),
            keys: self.toks[lo..hi]
                .iter()
                .flat_map(|&w| read.key(embed, w))
                .collect(),
        })
    }
}

/// Gradients of a story read's parameters, in their own layouts.
#[derive(Clone, Debug, PartialEq)]
pub struct StoryReadGrads {
    /// rows x d.
    pub values: Vec<f64>,
    /// din x rank.
    pub q: Vec<f64>,
    /// d x rank.
    pub k: Vec<f64>,
    /// The distance parts' gradients, in their layouts (`None` for a read without them).
    pub distance: Option<crate::story::DistanceParts>,
}

impl StoryRead {
    fn check(
        &self,
        embed: &Embeddings,
        first: &[f64],
        cands: &StoryCandidates,
    ) -> Result<(), String> {
        let p = self.parts();
        if (embed.rows(), embed.d()) != (self.rows(), p.d) {
            return Err("the embedding and the value table differ in shape".into());
        }
        if first.len() != cands.positions * p.din {
            return Err(format!(
                "{} first-pass entries, {} positions x {} need {}",
                first.len(),
                cands.positions,
                p.din,
                cands.positions * p.din
            ));
        }
        if let Some(i) = first.iter().position(|x| !x.is_finite()) {
            return Err(format!("first-pass entry {i} is not finite"));
        }
        if let Some(&w) = cands.toks.iter().find(|&&w| w >= self.rows()) {
            return Err(format!("candidate word {w} is outside the value table"));
        }
        Ok(())
    }

    /// Every position's story read (positions x d; zero rows where there is no candidate), from
    /// the positions' first-pass states `first` (positions x din).
    pub fn reads(
        &self,
        embed: &Embeddings,
        first: &[f64],
        cands: &StoryCandidates,
    ) -> Result<Vec<f64>, String> {
        self.check(embed, first, cands)?;
        let (d, din) = (self.parts().d, self.parts().din);
        let per: Vec<Vec<f64>> = (0..cands.sentences())
            .into_par_iter()
            .map(|i| {
                let (at, len) = cands.spans[i];
                let mut out = vec![0.0; len * d];
                if let Some(ctx) = cands.context(self, embed, i) {
                    for t in 0..len {
                        let s1 = &first[(at + t) * din..(at + t + 1) * din];
                        self.add_read(s1, &ctx, &mut out[t * d..(t + 1) * d]);
                    }
                }
                out
            })
            .collect();
        Ok(per.concat())
    }

    /// Credit for the value table, `Q` and `K` from read credit `g` (positions x d).
    pub fn grads(
        &self,
        embed: &Embeddings,
        first: &[f64],
        cands: &StoryCandidates,
        g: &[f64],
    ) -> Result<StoryReadGrads, String> {
        self.check(embed, first, cands)?;
        let p = self.parts();
        let (d, din, rank) = (p.d, p.din, p.rank);
        if g.len() != cands.positions * d {
            return Err(format!(
                "credit has {} entries, {} positions x d {d} need {}",
                g.len(),
                cands.positions,
                cands.positions * d
            ));
        }
        if let Some(i) = g.iter().position(|x| !x.is_finite()) {
            return Err(format!("credit entry {i} is not finite"));
        }
        let zeros = || StoryReadGrads {
            values: vec![0.0; self.rows() * d],
            q: vec![0.0; din * rank],
            k: vec![0.0; d * rank],
            distance: p
                .distance
                .as_ref()
                .map(|_| crate::story::DistanceParts::zeros(p.window, d, din)),
        };
        let parts: Vec<StoryReadGrads> = part_ranges(cands.sentences())
            .into_par_iter()
            .map(|range| {
                let mut out = zeros();
                for i in range {
                    self.sentence_credit(embed, first, cands, g, i, &mut out);
                }
                out
            })
            .collect();
        let mut total = zeros();
        let add = |a: &mut [f64], b: &[f64]| a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        for part in &parts {
            add(&mut total.values, &part.values);
            add(&mut total.q, &part.q);
            add(&mut total.k, &part.k);
            if let (Some(a), Some(b)) = (&mut total.distance, &part.distance) {
                add(&mut a.value_maps, &b.value_maps);
                add(&mut a.query_bias, &b.query_bias);
                add(&mut a.bias, &b.bias);
            }
        }
        Ok(total)
    }

    fn sentence_credit(
        &self,
        embed: &Embeddings,
        first: &[f64],
        cands: &StoryCandidates,
        g: &[f64],
        i: usize,
        out: &mut StoryReadGrads,
    ) {
        let Some(ctx) = cands.context(self, embed, i) else {
            return;
        };
        let p = self.parts();
        let (d, din, rank) = (p.d, p.din, p.rank);
        let (at, len) = cands.spans[i];
        let (n, win) = (ctx.toks.len(), p.window);
        let mut key_credit = vec![0.0; n * rank];
        for t in 0..len {
            let s1 = &first[(at + t) * din..(at + t + 1) * din];
            let gt = &g[(at + t) * d..(at + t + 1) * d];
            let q = self.query(s1);
            let b = self.weights_of(&q, &ctx.keys, &ctx.dist, &self.distance_scores(s1));
            // the credit taken back through each distance's value map
            let h: Vec<Vec<f64>> = (1..=win).map(|dj| self.credit_to_table(gt, dj)).collect();
            let a: Vec<f64> = (0..n)
                .map(|j| {
                    let row = self.table_row(ctx.toks[j]);
                    row.iter()
                        .zip(&h[ctx.dist[j] - 1])
                        .map(|(x, y)| x * y)
                        .sum()
                })
                .collect();
            let abar: f64 = b.iter().zip(&a).map(|(x, y)| x * y).sum();
            let mut dq = vec![0.0; rank];
            let mut by_dist = vec![0.0; win];
            for j in 0..n {
                let (w, dj) = (ctx.toks[j], ctx.dist[j]);
                out.values[w * d..(w + 1) * d]
                    .iter_mut()
                    .zip(&h[dj - 1])
                    .for_each(|(o, x)| *o += b[j] * x);
                let ds = b[j] * (a[j] - abar);
                by_dist[dj - 1] += ds;
                let key = &ctx.keys[j * rank..(j + 1) * rank];
                for c in 0..rank {
                    dq[c] += ds * key[c];
                    key_credit[j * rank + c] += ds * q[c];
                }
            }
            for (c, &sc) in s1.iter().enumerate() {
                if sc != 0.0 {
                    out.q[c * rank..(c + 1) * rank]
                        .iter_mut()
                        .zip(&dq)
                        .for_each(|(o, x)| *o += sc * x);
                }
            }
            if let Some(dg) = &mut out.distance {
                let acc = self.by_distance(&b, &ctx);
                for (i, v) in acc.chunks(d).enumerate() {
                    let m = &mut dg.value_maps[i * d * d..(i + 1) * d * d];
                    for (c, &vc) in v.iter().enumerate() {
                        if vc != 0.0 {
                            m[c * d..(c + 1) * d]
                                .iter_mut()
                                .zip(gt)
                                .for_each(|(o, x)| *o += vc * x);
                        }
                    }
                }
                dg.bias.iter_mut().zip(&by_dist).for_each(|(o, x)| *o += x);
                for (c, &sc) in s1.iter().enumerate() {
                    if sc != 0.0 {
                        dg.query_bias[c * win..(c + 1) * win]
                            .iter_mut()
                            .zip(&by_dist)
                            .for_each(|(o, x)| *o += sc * x);
                    }
                }
            }
        }
        for (j, &w) in ctx.toks.iter().enumerate() {
            let e = embed.row(w);
            let kc = &key_credit[j * rank..(j + 1) * rank];
            for (c, &ec) in e.iter().enumerate() {
                if ec != 0.0 {
                    out.k[c * rank..(c + 1) * rank]
                        .iter_mut()
                        .zip(kc)
                        .for_each(|(o, x)| *o += ec * x);
                }
            }
        }
    }
}

impl Model {
    /// Every position's first-pass state `[Σ a e(tok) | g]` (positions x first-pass width,
    /// sentences in order) under the threshold policy: the story read's queries. Refused for
    /// models with the memory stage or without attention.
    pub fn first_pass_states(&self, seqs: &[Vec<usize>]) -> Result<Vec<f64>, String> {
        if self.memory.is_some() || !self.arm.attention {
            return Err("first-pass states need attention and no memory stage".into());
        }
        if let Some(&t) = seqs.iter().flatten().find(|&&t| t > self.v) {
            return Err(format!("token {t} out of range"));
        }
        let per: Vec<Vec<f64>> = seqs
            .par_iter()
            .map(|seq| {
                let mut fs = self.role_filters();
                let (mut first, mut x) = (Vec::new(), Vec::new());
                let mut out = Vec::with_capacity(seq.len() * self.first_pass_width());
                for t in 0..seq.len() {
                    if t > 0 {
                        self.advance_roles(&mut fs, seq[t - 1]);
                    }
                    let route = self.route_at(seq, t, &Policy::Threshold);
                    x.clear();
                    let (rt, _, _) = self.position(seq, t, &route, &fs, &mut first, &mut x);
                    out.extend(self.first_pass_at(seq, t, &route, &rt, &x, &first));
                }
                out
            })
            .collect();
        Ok(per.concat())
    }
}
