//! **The story read**: cross-sentence attention. A position reads the words of the story's last
//! `window` completed sentences, and the read is added to the sentence block's read columns.
//!
//! ```text
//!   candidates   the words w_j (END excluded) of the last `window` sentences, each with its
//!                distance (1 = the previous sentence)
//!   address      b_j = softmax_j( (s1(t) Q) · (e(w_j) K)        contextual query, lexical key
//!                               + s1(t) · U[:, d_j] + beta[d_j] )  a preference for a distance
//!   read         r_t += Σ_j b_j VP[w_j] (I + M_{d_j})            the value knows its distance
//! ```
//!
//! `s1(t)` is the position's first-pass state ([`crate::heads`]: its embedding read and role
//! columns), so the query is contextual; `e` is the embedding; `Q` (din x rank), `K` (d x rank)
//! and the value table `VP` (the embedding's shape) are learned by local credit through the
//! frozen readout ([`crate::fit::story_read`]). `Q = K = 0` is a uniform read of the candidates.
//! With no candidate (a story's first sentence, or only empty sentences) there is no read.
//!
//! The window is configuration, not a rule: how many sentences back a position can see.
//! **Distance** ([`DistanceParts`], optional). Every candidate carries how many sentences back it
//! stands (d = 1 is the previous sentence). With distance parts, the value of a word depends on
//! it, `VP[w] (I + M_d)` with one d x d map per distance, and the addressing may prefer a
//! distance, by context (`U`, din x window) and overall (`beta`, window). A value that says only
//! WHAT was mentioned cannot tell "an entity of this story" from "what was just said"; a readout
//! refit does not absorb the maps, because each distance has its own. `M = 0`, `U = 0`,
//! `beta = 0` is the read without them. All are linear maps of named quantities and one softmax
//! (no activation, no hidden stack).
//!
//! Reference: `q-lm/v6/bnd001.py` (PREV: the table, read uniformly), `v6/bnd002.py` (PQC: the
//! addressing; `BND_WIN` the window) and `v6/hist.py` (QLM-BND-005: the distance parts; its
//! state transitions `T` were a negative result and are not here).

use crate::embed::Embeddings;

/// The parts of a [`StoryRead`], named. Matrices are row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct StoryReadParts {
    /// Completed sentences a position reads back over (at least 1).
    pub window: usize,
    /// Width of a value (the block's read width).
    pub d: usize,
    /// Width of the query: the model's first-pass state.
    pub din: usize,
    /// Rank of the addressing.
    pub rank: usize,
    /// The value table VP, rows x d (a row per token id, as the embedding).
    pub values: Vec<f64>,
    /// din x rank.
    pub q: Vec<f64>,
    /// d x rank.
    pub k: Vec<f64>,
    /// What the read knows about distance; `None` for a read that ignores it.
    pub distance: Option<DistanceParts>,
}

/// The distance-aware parts of a story read: index `d - 1` holds distance d (1 = the previous
/// sentence) in every array.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceParts {
    /// Per-distance value maps M, window x d x d: the value read is `VP[w] (I + M_d)`.
    pub value_maps: Vec<f64>,
    /// U, din x window: the query's preference for each distance, `s1 · U[:, d]`.
    pub query_bias: Vec<f64>,
    /// beta, window: the overall preference for each distance.
    pub bias: Vec<f64>,
}

impl DistanceParts {
    /// Distance parts that change nothing, for a read of this shape.
    pub fn zeros(window: usize, d: usize, din: usize) -> Self {
        DistanceParts {
            value_maps: vec![0.0; window * d * d],
            query_bias: vec![0.0; din * window],
            bias: vec![0.0; window],
        }
    }
}

/// A fitted story read (see the module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct StoryRead {
    parts: StoryReadParts,
}

/// The candidates of one sentence's positions: the words of the story's recent sentences, each
/// word's distance in sentences, and each word's key `e(w) K` (computed once per sentence).
#[derive(Clone, Debug, PartialEq)]
pub struct StoryContext {
    pub(crate) toks: Vec<usize>,
    pub(crate) dist: Vec<usize>,
    /// candidates x rank.
    pub(crate) keys: Vec<f64>,
}

impl StoryContext {
    /// The candidate words, oldest sentence first.
    pub fn tokens(&self) -> &[usize] {
        &self.toks
    }
    /// Each candidate's distance in sentences (1 = the previous sentence).
    pub fn distances(&self) -> &[usize] {
        &self.dist
    }
}

impl StoryRead {
    /// Validated: positive sizes, matching shapes, finite entries.
    pub fn new(parts: StoryReadParts) -> Result<Self, String> {
        let p = &parts;
        if p.window == 0 || p.d == 0 || p.din == 0 || p.rank == 0 {
            return Err(format!(
                "a story read needs positive sizes (window {}, d {}, din {}, rank {})",
                p.window, p.d, p.din, p.rank
            ));
        }
        if p.values.is_empty() || !p.values.len().is_multiple_of(p.d) {
            return Err(format!(
                "the value table has {} entries, not rows of width {}",
                p.values.len(),
                p.d
            ));
        }
        for (name, a, want) in [("Q", &p.q, p.din * p.rank), ("K", &p.k, p.d * p.rank)] {
            if a.len() != want {
                return Err(format!("{name} has {} entries, expected {want}", a.len()));
            }
        }
        let mut all = vec![("the value table", &p.values), ("Q", &p.q), ("K", &p.k)];
        if let Some(dp) = &p.distance {
            for (name, a, want) in [
                ("M", &dp.value_maps, p.window * p.d * p.d),
                ("U", &dp.query_bias, p.din * p.window),
                ("beta", &dp.bias, p.window),
            ] {
                if a.len() != want {
                    return Err(format!("{name} has {} entries, expected {want}", a.len()));
                }
                all.push((name, a));
            }
        }
        for (name, a) in all {
            if let Some(i) = a.iter().position(|x| !x.is_finite()) {
                return Err(format!("{name} has a non-finite entry at {i}"));
            }
        }
        Ok(StoryRead { parts })
    }

    pub fn parts(&self) -> &StoryReadParts {
        &self.parts
    }
    pub fn window(&self) -> usize {
        self.parts.window
    }
    /// Rows of the value table (token ids it covers).
    pub fn rows(&self) -> usize {
        self.parts.values.len() / self.parts.d
    }

    /// A word's row of the value table.
    pub(crate) fn table_row(&self, word: usize) -> &[f64] {
        let d = self.parts.d;
        &self.parts.values[word * d..(word + 1) * d]
    }

    /// Adds `v (I + M_distance)` to `out` (d), for `v` (d) a weighted sum of table rows all read
    /// `distance` sentences back: the one place a value's distance acts. Without distance
    /// parts it adds `v`.
    pub fn add_mapped(&self, v: &[f64], distance: usize, out: &mut [f64]) {
        out.iter_mut().zip(v).for_each(|(o, x)| *o += x);
        if let Some(dp) = &self.parts.distance {
            let d = self.parts.d;
            let m = &dp.value_maps[(distance - 1) * d * d..distance * d * d];
            for (c, &vc) in v.iter().enumerate() {
                if vc != 0.0 {
                    out.iter_mut()
                        .zip(&m[c * d..(c + 1) * d])
                        .for_each(|(o, w)| *o += vc * w);
                }
            }
        }
    }

    /// Adds `weight ·` the value of `word` read `distance` sentences back to `out` (d).
    pub fn add_value(&self, word: usize, distance: usize, weight: f64, out: &mut [f64]) {
        let v: Vec<f64> = self.table_row(word).iter().map(|x| weight * x).collect();
        self.add_mapped(&v, distance, out);
    }

    /// Read credit `g` (d) taken back through a value's distance map: `g (I + M_distance)ᵀ`, the
    /// credit of the table row behind a value read `distance` sentences back.
    pub(crate) fn credit_to_table(&self, g: &[f64], distance: usize) -> Vec<f64> {
        let mut out = g.to_vec();
        if let Some(dp) = &self.parts.distance {
            let d = self.parts.d;
            let m = &dp.value_maps[(distance - 1) * d * d..distance * d * d];
            for (c, o) in out.iter_mut().enumerate() {
                *o += m[c * d..(c + 1) * d]
                    .iter()
                    .zip(g)
                    .map(|(w, x)| w * x)
                    .sum::<f64>();
            }
        }
        out
    }

    /// The addressing's preference for each distance at a position: `s1 · U[:, d] + beta[d]`
    /// (window entries, index d - 1); zeros without distance parts.
    pub(crate) fn distance_scores(&self, first: &[f64]) -> Vec<f64> {
        let w = self.parts.window;
        match &self.parts.distance {
            None => vec![0.0; w],
            Some(dp) => {
                let mut out = dp.bias.clone();
                for (c, &sc) in first.iter().enumerate() {
                    if sc != 0.0 {
                        out.iter_mut()
                            .zip(&dp.query_bias[c * w..(c + 1) * w])
                            .for_each(|(o, u)| *o += sc * u);
                    }
                }
                out
            }
        }
    }

    /// The candidates for the positions of a sentence that follows `recent` (completed
    /// sentences, oldest first, END excluded; at most the window's last are used). `None` when
    /// they hold no word.
    pub fn context<'a, I>(&self, embed: &Embeddings, recent: I) -> Option<StoryContext>
    where
        I: ExactSizeIterator<Item = &'a [usize]>,
    {
        let n = recent.len();
        let (mut toks, mut dist) = (Vec::new(), Vec::new());
        for (i, s) in recent.enumerate() {
            if n - i <= self.parts.window {
                toks.extend_from_slice(s);
                dist.extend(std::iter::repeat_n(n - i, s.len()));
            }
        }
        if toks.is_empty() {
            return None;
        }
        let keys = toks.iter().flat_map(|&w| self.key(embed, w)).collect();
        Some(StoryContext { toks, dist, keys })
    }

    /// A word's key `e(w) K` (rank).
    pub(crate) fn key(&self, embed: &Embeddings, word: usize) -> Vec<f64> {
        let (d, r) = (self.parts.d, self.parts.rank);
        let e = embed.row(word);
        let mut k = vec![0.0; r];
        for (c, &ec) in e.iter().enumerate().take(d) {
            if ec != 0.0 {
                k.iter_mut()
                    .zip(&self.parts.k[c * r..(c + 1) * r])
                    .for_each(|(o, w)| *o += ec * w);
            }
        }
        k
    }

    /// A position's query `s1 Q` (rank) from its first-pass state.
    pub(crate) fn query(&self, first: &[f64]) -> Vec<f64> {
        let r = self.parts.rank;
        debug_assert_eq!(first.len(), self.parts.din);
        let mut q = vec![0.0; r];
        for (c, &sc) in first.iter().enumerate() {
            if sc != 0.0 {
                q.iter_mut()
                    .zip(&self.parts.q[c * r..(c + 1) * r])
                    .for_each(|(o, w)| *o += sc * w);
            }
        }
        q
    }

    /// The unnormalised scores of a query over the candidates (arguments as
    /// [`StoryRead::weights_of`], which normalises them).
    fn scores_of(
        &self,
        query: &[f64],
        keys: &[f64],
        dist: &[usize],
        by_distance: &[f64],
    ) -> Vec<f64> {
        keys.chunks(self.parts.rank)
            .zip(dist)
            .map(|(k, &dj)| {
                k.iter().zip(query).map(|(a, b)| a * b).sum::<f64>() + by_distance[dj - 1]
            })
            .collect()
    }

    /// The softmax weights of a query over the candidates: keys (candidates x rank), each
    /// candidate's distance, and the position's distance scores ([`StoryRead::distance_scores`]).
    pub(crate) fn weights_of(
        &self,
        query: &[f64],
        keys: &[f64],
        dist: &[usize],
        by_distance: &[f64],
    ) -> Vec<f64> {
        let mut b = self.scores_of(query, keys, dist, by_distance);
        let mx = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut z = 0.0;
        for x in b.iter_mut() {
            *x = (*x - mx).exp();
            z += *x;
        }
        b.iter_mut().for_each(|x| *x /= z);
        b
    }

    /// The addressing weights of a position (first-pass state `first`) over the candidates.
    pub fn weights(&self, first: &[f64], ctx: &StoryContext) -> Vec<f64> {
        self.weights_of(
            &self.query(first),
            &ctx.keys,
            &ctx.dist,
            &self.distance_scores(first),
        )
    }

    /// The unnormalised addressing scores behind [`StoryRead::weights`].
    pub fn scores(&self, first: &[f64], ctx: &StoryContext) -> Vec<f64> {
        self.scores_of(
            &self.query(first),
            &ctx.keys,
            &ctx.dist,
            &self.distance_scores(first),
        )
    }

    /// Per distance (index d - 1), the weighted sum of the table rows read at that distance:
    /// `Σ_{j at d} b_j VP[w_j]` (window x d).
    pub(crate) fn by_distance(&self, b: &[f64], ctx: &StoryContext) -> Vec<f64> {
        let d = self.parts.d;
        let mut acc = vec![0.0; self.parts.window * d];
        for ((&w, &dist), &bj) in ctx.toks.iter().zip(&ctx.dist).zip(b) {
            acc[(dist - 1) * d..dist * d]
                .iter_mut()
                .zip(self.table_row(w))
                .for_each(|(a, v)| *a += bj * v);
        }
        acc
    }

    /// Adds the read of per-distance sums `acc` ([`StoryRead::by_distance`]) to `r` (d).
    pub(crate) fn add_distances(&self, acc: &[f64], r: &mut [f64]) {
        let d = self.parts.d;
        for (i, v) in acc.chunks(d).enumerate() {
            if v.iter().any(|&x| x != 0.0) {
                self.add_mapped(v, i + 1, r);
            }
        }
    }

    /// Adds the position's story read to `r` (d).
    pub fn add_read(&self, first: &[f64], ctx: &StoryContext, r: &mut [f64]) {
        let b = self.weights(first, ctx);
        self.add_distances(&self.by_distance(&b, ctx), r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(q: Vec<f64>, k: Vec<f64>, window: usize) -> StoryRead {
        StoryRead::new(StoryReadParts {
            window,
            d: 2,
            din: 2,
            rank: 1,
            // words 0..4: value rows
            values: vec![1.0, 0.0, 0.0, 1.0, 2.0, 2.0, -1.0, 0.5],
            q,
            k,
            distance: None,
        })
        .unwrap()
    }

    fn embed() -> Embeddings {
        Embeddings::dense(2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    }

    #[test]
    fn zero_addressing_reads_the_window_uniformly() {
        let r = read(vec![0.0, 0.0], vec![0.0, 0.0], 2);
        let recent: Vec<&[usize]> = vec![&[3], &[0, 1], &[2]];
        let ctx = r.context(&embed(), recent.into_iter()).unwrap();
        assert_eq!(
            ctx.tokens(),
            &[0, 1, 2],
            "the last two sentences, oldest first"
        );
        assert_eq!(ctx.distances(), &[2, 2, 1]);
        let mut out = vec![10.0, 20.0];
        r.add_read(&[0.3, -0.7], &ctx, &mut out);
        assert!((out[0] - 11.0).abs() < 1e-15 && (out[1] - 21.0).abs() < 1e-15);
    }

    #[test]
    fn addressing_is_the_softmax_of_query_times_key_by_hand() {
        // query s1 Q = 2 * 1 + 1 * 0 = 2; keys e(w) K: word 0 -> 1, word 1 -> -1
        let r = read(vec![1.0, 0.0], vec![1.0, -1.0], 1);
        let recent: Vec<&[usize]> = vec![&[0, 1]];
        let ctx = r.context(&embed(), recent.into_iter()).unwrap();
        let b = r.weights(&[2.0, 1.0], &ctx);
        let (a, c) = (2f64.exp(), (-2f64).exp());
        assert!((b[0] - a / (a + c)).abs() < 1e-15 && (b[1] - c / (a + c)).abs() < 1e-15);
    }

    #[test]
    fn no_word_means_no_read_and_malformed_parts_are_refused() {
        let r = read(vec![0.0, 0.0], vec![0.0, 0.0], 1);
        let none: Vec<&[usize]> = Vec::new();
        assert!(r.context(&embed(), none.into_iter()).is_none());
        let empty: Vec<&[usize]> = vec![&[1], &[]];
        assert!(
            r.context(&embed(), empty.into_iter()).is_none(),
            "an empty previous sentence is the window's one sentence"
        );
        let bad = |f: &dyn Fn(&mut StoryReadParts), what: &str| {
            let mut p = r.parts().clone();
            f(&mut p);
            let e = StoryRead::new(p).unwrap_err();
            assert!(e.contains(what), "{e} should mention {what}");
        };
        bad(&|p| p.window = 0, "positive sizes");
        bad(&|p| p.values.push(0.0), "value table has 9");
        bad(&|p| p.values.clear(), "value table has 0");
        bad(&|p| p.q.push(0.0), "Q has 3");
        bad(&|p| p.k.clear(), "K has 0");
        bad(&|p| p.k[0] = f64::NAN, "K has a non-finite");
        bad(
            &|p| p.values[2] = f64::INFINITY,
            "the value table has a non-finite",
        );
        let with = |f: &dyn Fn(&mut DistanceParts)| {
            let mut p = r.parts().clone();
            let mut dp = DistanceParts::zeros(p.window, p.d, p.din);
            f(&mut dp);
            p.distance = Some(dp);
            StoryRead::new(p)
        };
        assert!(with(&|_| ()).is_ok());
        let e = |f: &dyn Fn(&mut DistanceParts)| with(f).unwrap_err();
        assert!(e(&|dp| dp.value_maps.push(0.0)).contains("M has 5"));
        assert!(e(&|dp| dp.query_bias.clear()).contains("U has 0"));
        assert!(e(&|dp| dp.bias.push(0.0)).contains("beta has 2"));
        assert!(e(&|dp| dp.bias[0] = f64::NAN).contains("beta has a non-finite"));
    }

    #[test]
    fn distance_parts_by_hand() {
        // two sentences back: word 0 at distance 2, word 1 at distance 1; uniform lexical scores
        let mut p = read(vec![0.0, 0.0], vec![0.0, 0.0], 2).parts().clone();
        let mut dp = DistanceParts::zeros(2, 2, 2);
        // M_1 = [[0, 1], [0, 0]] (distance 1), M_2 = [[2, 0], [0, 0]] (distance 2)
        dp.value_maps = vec![0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0];
        // beta prefers distance 1 by ln 3; U adds s1[0] to distance 2
        dp.bias = vec![3f64.ln(), 0.0];
        dp.query_bias = vec![0.0, 1.0, 0.0, 0.0];
        p.distance = Some(dp);
        let r = StoryRead::new(p).unwrap();
        let recent: Vec<&[usize]> = vec![&[0], &[1]];
        let ctx = r.context(&embed(), recent.into_iter()).unwrap();
        assert_eq!(ctx.distances(), &[2, 1]);
        // s1 = [0, 5]: scores [0, ln 3] -> b = [1/4, 3/4]
        let b = r.weights(&[0.0, 5.0], &ctx);
        assert!((b[0] - 0.25).abs() < 1e-15 && (b[1] - 0.75).abs() < 1e-15);
        // values: word 0 = [1, 0] at distance 2 -> [1, 0] + [2, 0] = [3, 0];
        //         word 1 = [0, 1] at distance 1 -> [0, 1] + [0, 0] = [0, 1]
        let mut out = vec![0.0, 0.0];
        r.add_read(&[0.0, 5.0], &ctx, &mut out);
        assert!((out[0] - 0.75).abs() < 1e-15 && (out[1] - 0.75).abs() < 1e-15);
        // s1 = [ln 3, 0]: U lifts distance 2 by ln 3 -> equal scores
        let b = r.weights(&[3f64.ln(), 0.0], &ctx);
        assert!((b[0] - 0.5).abs() < 1e-15);
        let mut one = vec![0.0, 0.0];
        r.add_value(0, 2, 2.0, &mut one);
        assert_eq!(one, vec![6.0, 0.0]);
        assert_eq!(r.credit_to_table(&[1.0, 10.0], 1), vec![11.0, 10.0]);
    }
}
