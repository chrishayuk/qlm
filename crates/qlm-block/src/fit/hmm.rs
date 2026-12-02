//! **Fitting the HMM of contextual roles: Baum-Welch** (EM by expected counts, no gradient).
//!
//! Each iteration accumulates expected counts per sentence (scaled forward-backward; the
//! forward pass is the HMM's own filter, [`Hmm::filter_step`]), adds smoothing (1e-3 for
//! transitions and start, 1e-6 for emissions) and renormalises. The E-step runs over sentences
//! in parallel. Per-chunk counts are merged in chunk order, so the result is deterministic for
//! a given chunk size. The reference is `q-lm/v5/hmm.py`.

use crate::hmm::Hmm;
use rayon::prelude::*;

impl Hmm {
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
        let mut pred = vec![0.0; k];
        for ids in sents {
            let t_len = ids.len();
            al.resize(t_len * k, 0.0);
            sc.resize(t_len, 0.0);
            // scaled forward: alpha_t is the filter's posterior, the scale its normaliser
            pred.copy_from_slice(&self.pi);
            for t in 0..t_len {
                sc[t] = self.filter_step(&mut pred, &mut al[t * k..(t + 1) * k], ids[t]);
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
