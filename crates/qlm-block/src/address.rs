//! **Address.** Bilinear query-key relevance between the current node and earlier nodes:
//!
//! `s(t, j) = (q_cur M) . k_j + bb[b] + q_cur . qb[b]`, where `b = band(t - 1 - j)`
//!
//! Here q and k are the addressing vectors (`eq1`: the first DQ embedding dimensions
//! renormalised, then a constant 1) and the band is the distance's bucket. The qb term is
//! present only when the checkpoint has qb (see [`Relevance::qb`]).
//!
//! [`top_k`] is the shared selection rule ("find the most relevant keys"), used by attention
//! routing and by the memory's nearest-key lookup.

/// The learned relevance: a bilinear form and band biases. Swappable, so the same addressing
/// can rank by an alternative relevance (e.g. a refitted one) without changing the model.
#[derive(Clone, Debug)]
pub struct Relevance {
    pub m: Vec<f64>, // q1 x q1, row-major
    pub bb: [f64; 4],
    /// Optional query-dependent band offsets (4 x q1, row-major): adds `q · qb[band]` to every
    /// candidate's score, so a band's preference depends on the query (ATTENTION-LEARN-003).
    /// `None` in the original F-series checkpoints; present (4 x 17) in the learned-attention
    /// checkpoints derived by ATTENTION-SCALE-001 (e.g. fblock-F1-100k-att-learnBC, -learnB).
    pub qb: Option<Vec<f64>>,
}

impl Relevance {
    /// The content term `q M k` of a query and a key (addressing vectors, q1 each).
    pub fn content(&self, q: &[f64], k: &[f64]) -> f64 {
        let q1 = q.len();
        let mut content = 0.0;
        for (a, &qa) in q.iter().enumerate() {
            for (c, &kc) in k.iter().enumerate() {
                content += qa * self.m[a * q1 + c] * kc;
            }
        }
        content
    }

    /// The distance term of band `b`: `bb[b]` plus qb's constant column (addressing vectors
    /// end in a constant 1, so that column does not depend on the query).
    pub fn distance(&self, b: usize, q1: usize) -> f64 {
        self.bb[b] + self.qb.as_ref().map_or(0.0, |qb| qb[b * q1 + q1 - 1])
    }

    /// The distance-by-query term of band `b`: `q . qb[b]` without the constant column.
    pub fn by_query(&self, q: &[f64], b: usize) -> f64 {
        let q1 = q.len();
        self.band_offsets(q)[b]
            - self
                .qb
                .as_ref()
                .map_or(0.0, |qb| q[q1 - 1] * qb[b * q1 + q1 - 1])
    }

    /// q · qb[b] for each band (zeros without qb).
    fn band_offsets(&self, q: &[f64]) -> [f64; 4] {
        let mut o = [0.0; 4];
        if let Some(qb) = &self.qb {
            let q1 = q.len();
            for (b, ob) in o.iter_mut().enumerate() {
                *ob = q
                    .iter()
                    .zip(&qb[b * q1..(b + 1) * q1])
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        o
    }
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
        let qy = self.query(self.vec(cur), rel);
        (0..t - 1)
            .map(|j| self.key_score(&qy, self.vec(seq[j]), t - 1 - j, rel))
            .collect()
    }

    /// A query's per-position terms: `q M` and `q . qb[band]` for every band. Computed once per
    /// position and shared by every earlier key ([`Addressing::key_score`]).
    pub fn query(&self, q: &[f64], rel: &Relevance) -> Query {
        let q1 = self.q1;
        let mut qm = vec![0.0; q1];
        for (a, &qa) in q.iter().enumerate() {
            for (c, o) in qm.iter_mut().enumerate() {
                *o += qa * rel.m[a * q1 + c];
            }
        }
        Query {
            qm,
            bo: rel.band_offsets(q),
        }
    }

    /// The relevance of key vector `k` at distance `dist` for a prepared query:
    /// `(q M) . k + bb[band] + q . qb[band]`. The earlier words' scores ([`Addressing::scores`])
    /// and the working-graph attention (`crate::token_graph`) both compute it here, so they agree
    /// bit for bit.
    pub fn key_score(&self, qy: &Query, k: &[f64], dist: usize, rel: &Relevance) -> f64 {
        let b = self.band(dist);
        qy.qm.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() + rel.bb[b] + qy.bo[b]
    }

    /// One candidate's relevance split into its terms, for inspection: `[content, distance,
    /// query-dependent distance]`.
    /// - content: q M k, which depends on the candidate word;
    /// - distance: the part that depends only on the band, the same for every query:
    ///   `bb[band]` plus qb's term on the query's constant last component (eq1 ends in 1, so in
    ///   ATTENTION-LEARN-003's B and BC, whose bb is 0, the band preference lives there);
    /// - query-dependent distance: the rest of `q · qb[band]`.
    ///
    /// Their sum equals [`Addressing::score`] up to rounding (summed in a different order).
    pub fn score_parts(&self, cur: usize, tok: usize, dist: usize, rel: &Relevance) -> [f64; 3] {
        let q = self.vec(cur);
        debug_assert_eq!(
            q[self.q1 - 1],
            1.0,
            "addressing vectors end in a constant 1"
        );
        let b = self.band(dist);
        [
            rel.content(q, self.vec(tok)),
            rel.distance(b, self.q1),
            rel.by_query(q, b),
        ]
    }

    /// The addressing vector (query or key) of a token: its `eq1` row.
    pub fn vector(&self, tok: usize) -> &[f64] {
        self.vec(tok)
    }

    /// Relevance of one node token `tok` at distance `dist` for query token `cur` (the same
    /// bilinear form; used for the optional self and START candidates).
    pub fn score(&self, cur: usize, tok: usize, dist: usize, rel: &Relevance) -> f64 {
        self.pair_score(self.vec(cur), self.vec(tok), dist, rel)
    }

    /// [`Addressing::score`] on addressing vectors: `Σ_a Σ_c q_a M[a, c] k_c + bb[band] +
    /// q . qb[band]`, summed in that order (the order the self and START candidates have always
    /// used; it differs in rounding from [`Addressing::key_score`]'s).
    pub fn pair_score(&self, q: &[f64], k: &[f64], dist: usize, rel: &Relevance) -> f64 {
        let q1 = self.q1;
        let mut s = 0.0;
        for (a, &qa) in q.iter().enumerate() {
            for (c, &kc) in k.iter().enumerate() {
                s += qa * rel.m[a * q1 + c] * kc;
            }
        }
        let b = self.band(dist);
        s + rel.bb[b] + rel.band_offsets(q)[b]
    }
}

/// A query's per-position terms ([`Addressing::query`]).
#[derive(Clone, Debug)]
pub struct Query {
    qm: Vec<f64>,
    bo: [f64; 4],
}

/// One pass over an ordered address set. Keep the first equal rank.
/// Include the occurrence position in the rank when the latest witness wins.
pub(crate) fn best<T, K: PartialOrd>(
    candidates: impl Iterator<Item = T>,
    rank: impl Fn(&T) -> K,
) -> Option<T> {
    candidates
        .map(|x| (rank(&x), x))
        .reduce(|a, b| if b.0 > a.0 { b } else { a })
        .map(|(_, x)| x)
}

/// The top `k` of `scores` (descending, ties by index) among the indices passing `keep`.
///
/// The order (descending score, ties by index) is a total order on the candidates, so a partial
/// selection followed by sorting only the selected ones gives exactly the full sort's first k.
/// That is used when k is small against the candidates (memory lookups: 4 of ~1,000 keys).
pub fn top_k(scores: &[f64], k: usize, keep: impl Fn(usize, f64) -> bool) -> Vec<usize> {
    let candidates = (0..scores.len()).filter(|&j| keep(j, scores[j]));
    if k == 1 && !scores.iter().any(|s| s.is_nan()) {
        return best(candidates, |&j| scores[j]).into_iter().collect();
    }
    let mut c: Vec<usize> = candidates.collect();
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

#[cfg(test)]
mod ranking_tests {
    use super::*;

    #[test]
    fn a_single_choice_has_the_same_order_as_the_reference() {
        let scores = [0., 1., 1., -0., f64::NEG_INFINITY];
        for mask in 0..(1 << scores.len()) {
            let keep = |j: usize, _: f64| mask & (1 << j) != 0;
            assert_eq!(top_k(&scores, 1, keep), top_k_full_sort(&scores, 1, keep));
        }
        assert_eq!(best(0..scores.len(), |&i| scores[i]), Some(1));
        assert_eq!(best(0..scores.len(), |&i| (scores[i], i)), Some(2));
    }
}
