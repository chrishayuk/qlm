//! **Address.** Bilinear query-key relevance between the current node and earlier nodes:
//!
//! s(t, j) = (q_cur M) . k_j + bb[band(t - 1 - j)]
//!
//! where q and k are the addressing vectors (`eq1`: the first DQ embedding dimensions
//! renormalised, then a constant 1) and the band is the distance's bucket.
//!
//! [`top_k`] is the shared selection rule ("find the most relevant keys"), used by attention
//! routing and by the memory's nearest-key lookup.

/// The learned relevance: a bilinear form and band biases. Swappable, so the same addressing
/// can rank by an alternative relevance (e.g. a refitted one) without changing the model.
#[derive(Clone, Debug)]
pub struct Relevance {
    pub m: Vec<f64>, // q1 x q1, row-major
    pub bb: [f64; 4],
}

/// Addressing vectors and the distance bands.
#[derive(Clone, Debug)]
pub struct Addressing {
    pub q1: usize,     // DQ + 1
    pub eq1: Vec<f64>, // tokens x q1
    pub bands: [usize; 3],
}

impl Addressing {
    pub fn band(&self, dist: usize) -> usize {
        let b = &self.bands;
        if dist <= b[0] {
            0
        } else if dist <= b[1] {
            1
        } else if dist <= b[2] {
            2
        } else {
            3
        }
    }

    fn vec(&self, tok: usize) -> &[f64] {
        &self.eq1[tok * self.q1..(tok + 1) * self.q1]
    }

    /// Relevance of every earlier node j < t - 1 at position t, for query token `cur`.
    pub fn scores(&self, cur: usize, seq: &[usize], t: usize, rel: &Relevance) -> Vec<f64> {
        if t < 2 {
            return Vec::new();
        }
        let q1 = self.q1;
        let mut qm = vec![0.0; q1];
        for (a, &qa) in self.vec(cur).iter().enumerate() {
            for (c, o) in qm.iter_mut().enumerate() {
                *o += qa * rel.m[a * q1 + c];
            }
        }
        (0..t - 1)
            .map(|j| {
                qm.iter()
                    .zip(self.vec(seq[j]))
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    + rel.bb[self.band(t - 1 - j)]
            })
            .collect()
    }

    /// Relevance of one node token `tok` at distance `dist` for query token `cur` (the same
    /// bilinear form; used for the optional self and START candidates).
    pub fn score(&self, cur: usize, tok: usize, dist: usize, rel: &Relevance) -> f64 {
        let q1 = self.q1;
        let mut s = 0.0;
        for (a, &qa) in self.vec(cur).iter().enumerate() {
            for (c, &kc) in self.vec(tok).iter().enumerate() {
                s += qa * rel.m[a * q1 + c] * kc;
            }
        }
        s + rel.bb[self.band(dist)]
    }
}

/// The top `k` of `scores` (descending, ties by index) among the indices passing `keep`.
///
/// The order (descending score, ties by index) is a total order on the candidates, so a partial
/// selection followed by sorting only the selected ones gives exactly the full sort's first k.
/// That is used when k is small against the candidates (memory lookups: 4 of ~1,000 keys).
pub fn top_k(scores: &[f64], k: usize, keep: impl Fn(usize, f64) -> bool) -> Vec<usize> {
    let mut c: Vec<usize> = (0..scores.len()).filter(|&j| keep(j, scores[j])).collect();
    let order = |a: &usize, b: &usize| {
        scores[*b]
            .partial_cmp(&scores[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    };
    if k == 0 {
        return Vec::new();
    }
    if k < c.len() && c.len() > 4 * k {
        c.select_nth_unstable_by(k - 1, order);
        c.truncate(k);
    }
    c.sort_by(order);
    c.truncate(k);
    c
}

/// The reference selection (a full stable sort), kept for the contract tests.
pub fn top_k_full_sort(scores: &[f64], k: usize, keep: impl Fn(usize, f64) -> bool) -> Vec<usize> {
    let mut c: Vec<usize> = (0..scores.len()).filter(|&j| keep(j, scores[j])).collect();
    c.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    c.truncate(k);
    c
}
