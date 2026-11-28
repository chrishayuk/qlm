//! A discrete HMM over tokens: start distribution `pi` (K), transitions `a` (K x K, row
//! from-state), emissions `e` (K x V1, V1 = vocabulary + END). Dense row-major `Vec<f64>`.
//!
//! The semantics are `q-lm/v5/hmm.py`'s:
//! - the predictive state before the first token is `pi`;
//! - after reading token y: post = a_pred * E[:, y], normalised; next a_pred = post @ A;
//! - P(y | prefix) = a_pred @ E[:, y].
//!
//! Baum-Welch accumulates expected counts per sentence (scaled forward-backward), adds
//! smoothing (1e-3 for transitions and start, 1e-6 for emissions) and renormalises. The
//! E-step runs over sentences in parallel. Per-chunk counts are merged in chunk order, so the
//! result is deterministic for a given chunk size.

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Hmm {
    pub k: usize,
    pub v1: usize,
    pub pi: Vec<f64>,
    pub a: Vec<f64>,
    pub e: Vec<f64>,
}

/// One sentence's forward pass: role posteriors after each token, and each token's probability.
pub struct Forward {
    pub posteriors: Vec<Vec<f64>>,
    pub probs: Vec<f64>,
}

impl Hmm {
    pub fn new(k: usize, v1: usize, pi: Vec<f64>, a: Vec<f64>, e: Vec<f64>) -> Self {
        assert_eq!(pi.len(), k);
        assert_eq!(a.len(), k * k);
        assert_eq!(e.len(), k * v1);
        Hmm { k, v1, pi, a, e }
    }

    #[inline]
    fn emit(&self, s: usize, y: usize) -> f64 {
        self.e[s * self.v1 + y]
    }

    /// pred @ A
    fn step(&self, post: &[f64], out: &mut [f64]) {
        out.iter_mut().for_each(|x| *x = 0.0);
        for (i, &p) in post.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            let row = &self.a[i * self.k..(i + 1) * self.k];
            for (o, &aij) in out.iter_mut().zip(row) {
                *o += p * aij;
            }
        }
    }

    pub fn forward(&self, ids: &[usize]) -> Forward {
        let k = self.k;
        let mut pred = self.pi.clone();
        let mut next = vec![0.0; k];
        let (mut posteriors, mut probs) =
            (Vec::with_capacity(ids.len()), Vec::with_capacity(ids.len()));
        for &y in ids {
            let mut post: Vec<f64> = (0..k).map(|s| pred[s] * self.emit(s, y)).collect();
            let z: f64 = post.iter().sum();
            probs.push(z);
            post.iter_mut().for_each(|x| *x /= z);
            self.step(&post, &mut next);
            std::mem::swap(&mut pred, &mut next);
            posteriors.push(post);
        }
        Forward { posteriors, probs }
    }

    /// P(next token | sentence prefix) over all V1 tokens.
    pub fn full_dist(&self, prefix: &[usize]) -> Vec<f64> {
        let k = self.k;
        let mut pred = self.pi.clone();
        let mut next = vec![0.0; k];
        for &y in prefix {
            let mut post: Vec<f64> = (0..k).map(|s| pred[s] * self.emit(s, y)).collect();
            let z: f64 = post.iter().sum();
            post.iter_mut().for_each(|x| *x /= z);
            self.step(&post, &mut next);
            std::mem::swap(&mut pred, &mut next);
        }
        let mut out = vec![0.0; self.v1];
        for (s, &p) in pred.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            for (o, &x) in out.iter_mut().zip(&self.e[s * self.v1..(s + 1) * self.v1]) {
                *o += p * x;
            }
        }
        out
    }

    /// Log-likelihood (natural log) of sentences (each including its END token).
    pub fn log_likelihood(&self, sents: &[Vec<usize>]) -> f64 {
        sents
            .par_iter()
            .map(|s| self.forward(s).probs.iter().map(|p| p.ln()).sum::<f64>())
            .sum()
    }

    /// One Baum-Welch iteration over sentences (each including its END token). Returns the
    /// training log-likelihood (natural log) under the parameters before the update.
    pub fn baum_welch_step(&mut self, sents: &[Vec<usize>], chunk: usize) -> f64 {
        let (k, v1) = (self.k, self.v1);
        // Bounded memory, deterministic: chunks are counted in parallel a group at a time (at
        // most `group` count tables alive), and every table is added in chunk order, so the
        // sums are the same as collecting them all first.
        let chunks: Vec<&[Vec<usize>]> = sents.chunks(chunk.max(1)).collect();
        let group = 2 * rayon::current_num_threads().max(1);
        let mut tot = Counts::new(k, v1);
        for g in chunks.chunks(group) {
            let parts: Vec<Counts> = g.par_iter().map(|c| self.expected_counts(c)).collect();
            for p in parts {
                tot.add(&p);
            }
        }
        let norm_rows = |m: &mut [f64], cols: usize, add: f64| {
            for row in m.chunks_mut(cols) {
                row.iter_mut().for_each(|x| *x += add);
                let z: f64 = row.iter().sum();
                row.iter_mut().for_each(|x| *x /= z);
            }
        };
        norm_rows(&mut tot.a, k, 1e-3);
        norm_rows(&mut tot.e, v1, 1e-6);
        norm_rows(&mut tot.pi, k, 1e-3);
        self.a = tot.a;
        self.e = tot.e;
        self.pi = tot.pi;
        tot.ll
    }

    fn expected_counts(&self, sents: &[Vec<usize>]) -> Counts {
        let k = self.k;
        let mut c = Counts::new(k, self.v1);
        let mut al: Vec<f64> = Vec::new();
        let mut sc: Vec<f64> = Vec::new();
        let mut tmp = vec![0.0; k];
        for ids in sents {
            let t_len = ids.len();
            al.resize(t_len * k, 0.0);
            sc.resize(t_len, 0.0);
            // scaled forward
            for s in 0..k {
                al[s] = self.pi[s] * self.emit(s, ids[0]);
            }
            sc[0] = al[..k].iter().sum();
            for s in 0..k {
                al[s] /= sc[0];
            }
            for t in 1..t_len {
                let (prev, cur) = al.split_at_mut(t * k);
                self.step(&prev[(t - 1) * k..], &mut tmp);
                let y = ids[t];
                let mut z = 0.0;
                for s in 0..k {
                    let x = tmp[s] * self.emit(s, y);
                    cur[s] = x;
                    z += x;
                }
                sc[t] = z;
                for x in cur[..k].iter_mut() {
                    *x /= z;
                }
            }
            c.ll += sc.iter().map(|x| x.ln()).sum::<f64>();
            // scaled backward with expected counts
            let mut be = vec![1.0; k];
            let mut eb = vec![0.0; k];
            add_gamma(
                &mut c.e,
                self.v1,
                &al[(t_len - 1) * k..t_len * k],
                &be,
                ids[t_len - 1],
            );
            for t in (0..t_len - 1).rev() {
                let y1 = ids[t + 1];
                for s in 0..k {
                    eb[s] = self.emit(s, y1) * be[s];
                }
                let at = &al[t * k..(t + 1) * k];
                let ct = sc[t + 1];
                for i in 0..k {
                    let ai = at[i] / ct;
                    if ai == 0.0 {
                        continue;
                    }
                    let arow = &self.a[i * k..(i + 1) * k];
                    let crow = &mut c.a[i * k..(i + 1) * k];
                    for j in 0..k {
                        crow[j] += ai * eb[j] * arow[j];
                    }
                }
                for i in 0..k {
                    let arow = &self.a[i * k..(i + 1) * k];
                    be[i] = arow.iter().zip(&eb).map(|(x, y)| x * y).sum::<f64>() / ct;
                }
                add_gamma(&mut c.e, self.v1, at, &be, ids[t]);
                if t == 0 {
                    let g: Vec<f64> = at.iter().zip(&be).map(|(x, y)| x * y).collect();
                    let z: f64 = g.iter().sum();
                    for (p, x) in c.pi.iter_mut().zip(g) {
                        *p += x / z;
                    }
                }
            }
            if t_len == 1 {
                let g: Vec<f64> = al[..k].to_vec();
                let z: f64 = g.iter().sum();
                for (p, x) in c.pi.iter_mut().zip(g) {
                    *p += x / z;
                }
            }
        }
        c
    }
}

fn add_gamma(e: &mut [f64], v1: usize, al: &[f64], be: &[f64], y: usize) {
    let z: f64 = al.iter().zip(be).map(|(a, b)| a * b).sum();
    for (s, (a, b)) in al.iter().zip(be).enumerate() {
        e[s * v1 + y] += a * b / z;
    }
}

struct Counts {
    a: Vec<f64>,
    e: Vec<f64>,
    pi: Vec<f64>,
    ll: f64,
}

impl Counts {
    fn new(k: usize, v1: usize) -> Self {
        Counts {
            a: vec![0.0; k * k],
            e: vec![0.0; k * v1],
            pi: vec![0.0; k],
            ll: 0.0,
        }
    }
    fn add(&mut self, o: &Counts) {
        for (x, y) in self.a.iter_mut().zip(&o.a) {
            *x += y;
        }
        for (x, y) in self.e.iter_mut().zip(&o.e) {
            *x += y;
        }
        for (x, y) in self.pi.iter_mut().zip(&o.pi) {
            *x += y;
        }
        self.ll += o.ll;
    }
}
