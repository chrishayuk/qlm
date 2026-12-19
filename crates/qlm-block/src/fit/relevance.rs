//! **Least-squares relevance**: the addressing tables of the base model (F1), fitted in closed form from an embedding
//! and sentences. This is the engine's port of q-lm `v6/fblock.py` (commit 6873f16, sha256 30488463…a732), lines
//! 69-122, the fit with no local credit through a frozen readout (principles §3): every stage is a ridge regression.
//!
//! 1. **Inputs** ([`inputs`]). `ein` is the embedding with each row normalised (floor [`InputSpec::norm_floor`]),
//!    then a zero row for `END` (a target only), then `START`: the mean of every sentence's first-word row,
//!    normalised. `eq1` is `ein`'s first `dq` columns, each row renormalised (same floor), with a column of ones.
//! 2. **Baseline map** ([`baseline_map`]). `A` is the ridge regression of the next word's row of `ein` on
//!    `[ein(cur); 1]`, over every position of every sentence with `END` appended, `cur` being `START` then the
//!    sentence. The ridge is `scale · trace(X1) / (d + 1)`.
//! 3. **Relevance** ([`relevance`]). For every position `t` and every earlier node `j <= t - 2` of a sentence of at
//!    least 3 tokens (with `END`), the target is `res(t) · ein(seq j)`, where `res(t) = ein(seq t) - [ein(cur t); 1] A`.
//!    The features are the outer product `eq1(cur t) ⊗ eq1(seq j)`, then the one-hot band of the distance `t - 1 - j`
//!    (`<= bands[0]`, `<= bands[1]`, `<= bands[2]`, beyond). `M` (`(dq+1) x (dq+1)`) and `bb` (4) are the ridge
//!    solution with ridge `scale · trace(XᵀX) / P`, `P = (dq + 1)² + 4`.
//!
//! **The normal equations by running sums.** The reference forms each pair's feature row. Because a row is an outer
//! product `q ⊗ k`, `XᵀX`'s `(q ⊗ k)` block is `Σ_t q qᵀ ⊗ K_t` with `K_t = Σ_{j <= t-2} k_j k_jᵀ` (a running sum),
//! and the band blocks need each band's sum of `k`, of `ein(seq j)` and its count, over a window of at most
//! `bands[2]` nodes. This forms the same system as the reference, in about `L` rather than `L²/2` Kronecker steps a
//! sentence; the order of summation differs, so parity is to rounding (tested against the direct accumulation and,
//! in the Python suite, against the reference).
//!
//! Every setting is the caller's: `dq`, the bands, both ridge scales and the floor. Read-time settings (`top`,
//! `soft`) are not fitted.

use qlm_wgraph::factorise::{Cholesky, FactoriseError};
use qlm_wgraph::linalg::Matrix;
use std::fmt;

/// The number of distance bands (three thresholds and beyond).
pub const BANDS: usize = 4;

/// Why a relevance fit refused.
#[derive(Clone, Debug, PartialEq)]
pub enum RelevanceError {
    /// `dq` is 0 or above the embedding's width.
    Dq { dq: usize, d: usize },
    /// A word id at or above the vocabulary (`V`, the embedding's rows), in this sentence.
    WordOutOfRange { sentence: usize, id: usize },
    /// No sentence has a word, so `START` has no first-word mean.
    NoFirstWord,
    /// The first-word mean has norm 0 (the reference divides by it with no floor).
    StartNorm,
    /// The bands are not increasing and positive.
    Bands([usize; 3]),
    /// A ridge scale or the floor is not positive and finite.
    Setting(&'static str, f64),
    /// A table's shape does not fit the others (what, rows, cols).
    Shape(&'static str, usize, usize),
    /// No pair of nodes to fit relevance on (every sentence has fewer than 3 tokens with END).
    NoPairs,
    /// A solve refused.
    Factorise(FactoriseError),
}

impl fmt::Display for RelevanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dq { dq, d } => write!(f, "dq {dq} is not in 1..={d}"),
            Self::WordOutOfRange { sentence, id } => {
                write!(
                    f,
                    "sentence {sentence}: word id {id} is not in the vocabulary"
                )
            }
            Self::NoFirstWord => write!(f, "no sentence has a word (START has no first-word mean)"),
            Self::StartNorm => write!(f, "the first-word mean has norm 0"),
            Self::Bands(b) => write!(f, "bands {b:?} are not increasing and positive"),
            Self::Setting(k, v) => write!(f, "{k} {v} is not positive and finite"),
            Self::Shape(k, r, c) => write!(f, "{k} is {r} x {c}, which does not fit"),
            Self::NoPairs => write!(
                f,
                "no (node, earlier node) pair: every sentence is shorter than 3 tokens"
            ),
            Self::Factorise(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RelevanceError {}

impl From<FactoriseError> for RelevanceError {
    fn from(e: FactoriseError) -> Self {
        Self::Factorise(e)
    }
}

/// How the input tables are built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputSpec {
    /// The addressing width: `eq1` holds `ein`'s first `dq` columns (then a column of ones).
    pub dq: usize,
    /// The floor under a row norm before it is divided by.
    pub norm_floor: f64,
}

/// The input tables: `ein` (`(V + 2) x d`: words, `END`, `START`) and `eq1` (`(V + 2) x (dq + 1)`). Built only
/// by [`Inputs::new`], which checks them, so [`baseline_map`] and [`relevance`] never see a table they cannot read.
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    ein: Matrix,
    eq1: Matrix,
}

/// What [`Inputs::new`] checks a table's shape against, for [`RelevanceError::Shape`].
pub mod tables {
    pub const EIN: &str = "ein (at least one word, END and START)";
    pub const EQ1_ROWS: &str = "eq1 (one row for each of ein's)";
    pub const EQ1_COLS: &str = "eq1 (dq + 1 columns, 1 <= dq <= ein's width)";
}

impl Inputs {
    /// The tables `ein` and `eq1`, checked: `ein` has at least 3 rows (one word, `END`, `START`); `eq1` has as many
    /// rows and between 2 and `d + 1` columns. Refused otherwise, before any read. (Every value is finite: a [`Matrix`]
    /// holds no other.)
    pub fn new(ein: Matrix, eq1: Matrix) -> Result<Self, RelevanceError> {
        let shape = |what, m: &Matrix| RelevanceError::Shape(what, m.rows(), m.cols());
        if ein.rows() < 3 {
            return Err(shape(tables::EIN, &ein));
        }
        if eq1.rows() != ein.rows() {
            return Err(shape(tables::EQ1_ROWS, &eq1));
        }
        if eq1.cols() < 2 || eq1.cols() > ein.cols() + 1 {
            return Err(shape(tables::EQ1_COLS, &eq1));
        }
        Ok(Inputs { ein, eq1 })
    }

    pub fn ein(&self) -> &Matrix {
        &self.ein
    }

    pub fn eq1(&self) -> &Matrix {
        &self.eq1
    }

    /// The vocabulary size `V`.
    pub fn v(&self) -> usize {
        self.ein.rows() - 2
    }
    fn end(&self) -> usize {
        self.v()
    }
    fn start(&self) -> usize {
        self.v() + 1
    }
}

/// The relevance tables: `m` (`(dq + 1) x (dq + 1)`) and the band biases `bb`.
#[derive(Clone, Debug, PartialEq)]
pub struct Relevance {
    pub m: Matrix,
    pub bb: [f64; BANDS],
}

fn positive(name: &'static str, v: f64) -> Result<f64, RelevanceError> {
    if v > 0.0 && v.is_finite() {
        Ok(v)
    } else {
        Err(RelevanceError::Setting(name, v))
    }
}

fn normalised(row: &[f64], floor: f64) -> Vec<f64> {
    let n = row.iter().map(|x| x * x).sum::<f64>().sqrt().max(floor);
    row.iter().map(|x| x / n).collect()
}

fn matrix(rows: usize, cols: usize, data: Vec<f64>) -> Matrix {
    Matrix::new(rows, cols, data).expect("rows x cols values, by construction")
}

fn check_words(sentences: &[Vec<usize>], v: usize) -> Result<(), RelevanceError> {
    for (i, s) in sentences.iter().enumerate() {
        if let Some(&id) = s.iter().find(|&&w| w >= v) {
            return Err(RelevanceError::WordOutOfRange { sentence: i, id });
        }
    }
    Ok(())
}

/// Builds `ein` and `eq1` from the embedding `e` (`V x d`, one row a word) and the sentences' first words.
pub fn inputs(
    e: &Matrix,
    sentences: &[Vec<usize>],
    spec: InputSpec,
) -> Result<Inputs, RelevanceError> {
    // a Matrix has no zero dimension (Matrix::new refuses one)
    let (v, d) = (e.rows(), e.cols());
    if spec.dq == 0 || spec.dq > d {
        return Err(RelevanceError::Dq { dq: spec.dq, d });
    }
    let floor = positive("norm_floor", spec.norm_floor)?;
    check_words(sentences, v)?;
    let mut ein = Vec::with_capacity((v + 2) * d);
    for w in 0..v {
        ein.extend(normalised(e.row(w), floor));
    }
    let firsts: Vec<usize> = sentences
        .iter()
        .filter_map(|s| s.first().copied())
        .collect();
    if firsts.is_empty() {
        return Err(RelevanceError::NoFirstWord);
    }
    let mut st = vec![0.0; d];
    for &w in &firsts {
        for (s, x) in st.iter_mut().zip(&ein[w * d..(w + 1) * d]) {
            *s += x;
        }
    }
    let n = firsts.len() as f64;
    st.iter_mut().for_each(|x| *x /= n);
    let norm = st.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm.is_nan() || norm <= 0.0 {
        return Err(RelevanceError::StartNorm);
    }
    ein.extend(std::iter::repeat_n(0.0, d)); // END
    ein.extend(st.iter().map(|x| x / norm)); // START
    let mut eq1 = Vec::with_capacity((v + 2) * (spec.dq + 1));
    for r in 0..v + 2 {
        eq1.extend(normalised(&ein[r * d..r * d + spec.dq], floor));
        eq1.push(1.0);
    }
    Inputs::new(matrix(v + 2, d, ein), matrix(v + 2, spec.dq + 1, eq1))
}

/// `seq` (the sentence with `END`) and `cur` (`START`, then `seq` but its last) of a sentence.
fn seq_cur(s: &[usize], end: usize, start: usize) -> (Vec<usize>, Vec<usize>) {
    let mut seq = s.to_vec();
    seq.push(end);
    let mut cur = vec![start];
    cur.extend_from_slice(&seq[..seq.len() - 1]);
    (seq, cur)
}

fn ridge_solve(mut h: Vec<f64>, n: usize, scale: f64) -> Result<Cholesky, RelevanceError> {
    let trace: f64 = (0..n).map(|i| h[i * n + i]).sum();
    let r = scale * trace / n as f64;
    for i in 0..n {
        h[i * n + i] += r;
    }
    Ok(Cholesky::factor(&h, n)?)
}

/// The baseline map `A` (`(d + 1) x d`): the ridge regression of `ein(next)` on `[ein(cur); 1]`.
pub fn baseline_map(
    inp: &Inputs,
    sentences: &[Vec<usize>],
    ridge_scale: f64,
) -> Result<Matrix, RelevanceError> {
    let scale = positive("ridge_scale", ridge_scale)?;
    check_words(sentences, inp.v())?;
    let d = inp.ein.cols();
    let n = d + 1;
    let (mut x1, mut xy) = (vec![0.0; n * n], vec![0.0; n * d]);
    let mut c = vec![0.0; n];
    for s in sentences {
        let (seq, cur) = seq_cur(s, inp.end(), inp.start());
        for (&y, &u) in seq.iter().zip(&cur) {
            c[..d].copy_from_slice(inp.ein.row(u));
            c[d] = 1.0;
            let ey = inp.ein.row(y);
            for i in 0..n {
                let ci = c[i];
                for j in 0..n {
                    x1[i * n + j] += ci * c[j];
                }
                for j in 0..d {
                    xy[i * d + j] += ci * ey[j];
                }
            }
        }
    }
    let ch = ridge_solve(x1, n, scale)?;
    let mut a = vec![0.0; n * d];
    let mut col = vec![0.0; n];
    for j in 0..d {
        for i in 0..n {
            col[i] = xy[i * d + j];
        }
        for (i, x) in ch.solve(&col)?.into_iter().enumerate() {
            a[i * d + j] = x;
        }
    }
    Ok(matrix(n, d, a))
}

/// The band of a distance `dist >= 1` (0..4).
fn band(dist: usize, bands: &[usize; 3]) -> usize {
    bands.iter().position(|&b| dist <= b).unwrap_or(3)
}

/// `M` and `bb` by ridge least squares over every (node, earlier node) pair of `sentences`, with `a` the baseline map.
pub fn relevance(
    inp: &Inputs,
    a: &Matrix,
    sentences: &[Vec<usize>],
    bands: [usize; 3],
    ridge_scale: f64,
) -> Result<Relevance, RelevanceError> {
    let scale = positive("ridge_scale", ridge_scale)?;
    if bands[0] == 0 || bands[0] >= bands[1] || bands[1] >= bands[2] {
        return Err(RelevanceError::Bands(bands));
    }
    check_words(sentences, inp.v())?;
    let d = inp.ein.cols();
    let q = inp.eq1.cols();
    if a.rows() != d + 1 || a.cols() != d {
        return Err(RelevanceError::Shape(
            "the baseline map",
            a.rows(),
            a.cols(),
        ));
    }
    let qq = q * q;
    let p = qq + BANDS;
    let (mut xtx, mut xty) = (vec![0.0; p * p], vec![0.0; p]);
    let mut pairs = 0usize;
    let win = bands[2];
    for s in sentences {
        let (seq, cur) = seq_cur(s, inp.end(), inp.start());
        let l = seq.len();
        if l < 3 {
            continue;
        }
        // running sums over the earlier nodes j <= t - 2: K = Σ k kᵀ, C = Σ e kᵀ (d x q), and totals of k and e
        let (mut kk, mut ce) = (vec![0.0; qq], vec![0.0; d * q]);
        let (mut ks, mut es, mut count) = (vec![0.0; q], vec![0.0; d], 0usize);
        let mut res = vec![0.0; d];
        for t in 2..l {
            let j = t - 2;
            let (kj, ej) = (inp.eq1.row(seq[j]), inp.ein.row(seq[j]));
            for x in 0..q {
                for y in 0..q {
                    kk[x * q + y] += kj[x] * kj[y];
                }
            }
            for x in 0..d {
                for y in 0..q {
                    ce[x * q + y] += ej[x] * kj[y];
                }
            }
            ks.iter_mut().zip(kj).for_each(|(s, k)| *s += k);
            es.iter_mut().zip(ej).for_each(|(s, e)| *s += e);
            count += 1;
            // res(t) = ein(seq t) - [ein(cur t); 1] A
            let (ec, ey) = (inp.ein.row(cur[t]), inp.ein.row(seq[t]));
            for (o, r) in res.iter_mut().enumerate() {
                let mut z = a.row(d)[o];
                for (i, x) in ec.iter().enumerate() {
                    z += x * a.row(i)[o];
                }
                *r = ey[o] - z;
            }
            let qt = inp.eq1.row(cur[t]);
            // the (q ⊗ k) block: Σ_t q qᵀ ⊗ K
            for a1 in 0..q {
                for c1 in 0..q {
                    let w = qt[a1] * qt[c1];
                    for b1 in 0..q {
                        let row = (a1 * q + b1) * p + c1 * q;
                        let kr = &kk[b1 * q..(b1 + 1) * q];
                        for (dst, k) in xtx[row..row + q].iter_mut().zip(kr) {
                            *dst += w * k;
                        }
                    }
                }
            }
            // y_t = Cᵀ res: Σ_j k_j (res · e_j)
            for b1 in 0..q {
                let mut yb = 0.0;
                for (x, r) in res.iter().enumerate() {
                    yb += r * ce[x * q + b1];
                }
                for a1 in 0..q {
                    xty[a1 * q + b1] += qt[a1] * yb;
                }
            }
            // the bands: each band's sum of k and e and its count, from the window near t and the totals
            let (mut kb, mut eb, mut nb) = (
                [vec![0.0; q], vec![0.0; q], vec![0.0; q], vec![0.0; q]],
                [vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d]],
                [0usize; BANDS],
            );
            let lo = j.saturating_sub(win - 1);
            for jj in lo..=j {
                let g = band(t - 1 - jj, &bands);
                debug_assert!(g < 3);
                kb[g]
                    .iter_mut()
                    .zip(inp.eq1.row(seq[jj]))
                    .for_each(|(s, k)| *s += k);
                eb[g]
                    .iter_mut()
                    .zip(inp.ein.row(seq[jj]))
                    .for_each(|(s, e)| *s += e);
                nb[g] += 1;
            }
            // beyond the last threshold: the totals less the windowed bands
            for x in 0..q {
                kb[3][x] = ks[x] - kb[0][x] - kb[1][x] - kb[2][x];
            }
            for x in 0..d {
                eb[3][x] = es[x] - eb[0][x] - eb[1][x] - eb[2][x];
            }
            nb[3] = count - nb[0] - nb[1] - nb[2];
            // an empty beyond band is exactly zero (totals less the window are rounding, not features)
            if nb[3] == 0 {
                kb[3].fill(0.0);
                eb[3].fill(0.0);
            }
            for g in 0..BANDS {
                let col = qq + g;
                for a1 in 0..q {
                    for b1 in 0..q {
                        let v = qt[a1] * kb[g][b1];
                        xtx[(a1 * q + b1) * p + col] += v;
                        xtx[col * p + a1 * q + b1] += v;
                    }
                }
                xtx[col * p + col] += nb[g] as f64;
                xty[col] += res.iter().zip(&eb[g]).map(|(r, e)| r * e).sum::<f64>();
            }
            pairs += count;
        }
    }
    if pairs == 0 {
        return Err(RelevanceError::NoPairs);
    }
    let w = ridge_solve(xtx, p, scale)?.solve(&xty)?;
    Ok(Relevance {
        m: matrix(q, q, w[..qq].to_vec()),
        bb: [w[qq], w[qq + 1], w[qq + 2], w[qq + 3]],
    })
}

#[cfg(test)]
#[path = "relevance_tests.rs"]
mod tests;
