//! Matrix factorisation for statistical estimation (principles: "matrix and tensor factorisation, e.g. SVD"): a
//! compressed sparse row matrix, a deterministic truncated SVD of it, the symmetric eigensolver that SVD uses, and
//! the Cholesky solve of a symmetric positive-definite system (least squares by its normal equations).
//!
//! **Determinism.** Every routine is a fixed sequence of floating-point operations: the same inputs give the same
//! bits on every run and thread count. The randomized SVD draws its test matrix from [`Gaussian`], a declared
//! generator (SplitMix64 and Box-Muller) seeded by the caller, so a factorisation is named by its inputs and its
//! [`SvdBudget`].
//!
//! **Bounds.** No routine has a default budget: the caller declares the oversampling, the power iterations, the seed
//! and the eigensolver's sweep limit. An eigensolver that does not converge within its sweeps is a refusal, never a
//! partial answer.

use std::fmt;

/// A `rows × cols` sparse matrix in compressed sparse row form: row `r`'s entries are `indices[indptr[r]..indptr[r +
/// 1]]` (columns, strictly increasing) and `data` at the same positions (finite).
#[derive(Clone, Debug, PartialEq)]
pub struct Csr {
    rows: usize,
    cols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<f64>,
}

/// Why a factorisation refused.
#[derive(Clone, Debug, PartialEq)]
pub enum FactoriseError {
    /// A sparse matrix whose parts do not fit together (lengths, offsets, column order or range).
    Malformed(&'static str),
    /// A value that is not finite.
    NotFinite,
    /// A rank of 0, or one above the smaller dimension.
    Rank {
        rank: usize,
        rows: usize,
        cols: usize,
    },
    /// The basis lost a column (the matrix has lower rank than asked).
    RankDeficient { column: usize },
    /// The eigensolver did not converge within its declared sweeps.
    NotConverged { sweeps: usize },
    /// A size computed from the caller's shape or budget does not fit in a `usize` (named).
    Overflow(&'static str),
    /// A matrix given as symmetric positive definite has a pivot that is not positive (at this row).
    NotPositiveDefinite { row: usize },
    /// A square system whose sides do not match (the matrix is `n x n`, the right-hand side has `got` entries).
    Shape { n: usize, got: usize },
}

impl fmt::Display for FactoriseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPositiveDefinite { row } => {
                write!(
                    f,
                    "the matrix is not positive definite (pivot {row} is not positive)"
                )
            }
            Self::Shape { n, got } => {
                write!(f, "a {n} x {n} system with a right-hand side of {got}")
            }
            FactoriseError::Malformed(m) => write!(f, "a malformed sparse matrix: {m}"),
            FactoriseError::Overflow(what) => write!(f, "{what} overflows"),
            FactoriseError::NotFinite => write!(f, "a value that is not finite"),
            FactoriseError::Rank { rank, rows, cols } => {
                write!(
                    f,
                    "rank {rank} for a {rows} x {cols} matrix (1 to the smaller dimension)"
                )
            }
            FactoriseError::RankDeficient { column } => {
                write!(
                    f,
                    "the basis lost column {column}: the matrix has lower rank than asked"
                )
            }
            FactoriseError::NotConverged { sweeps } => {
                write!(f, "the eigensolver did not converge in {sweeps} sweeps")
            }
        }
    }
}

impl std::error::Error for FactoriseError {}

/// The most `f64` values one allocation can hold (`isize::MAX` bytes): a length past it is refused, never a capacity
/// panic.
pub const MAX_VALUES: usize = isize::MAX as usize / std::mem::size_of::<f64>();

/// Beyond these magnitudes (2^±400) the eigensolver's sums of squares could overflow or underflow: it solves the matrix
/// scaled by a power of two instead (exact), so its decisions are those of the matrix as given.
const SCALE_ABOVE: f64 = 2.582249878086908e120;
const SCALE_BELOW: f64 = 3.872591914849318e-121;
/// The largest power-of-two exponent the scaled solve uses (2^±1000 is a normal f64).
const MAX_SCALE_EXP: i32 = 1000;

impl Csr {
    /// A matrix from its parts. Refused: `indptr` not `rows + 1` long, not starting at 0, decreasing, or not ending at
    /// `indices.len()`; `indices` and `data` of different lengths; a row's columns not strictly increasing or not
    /// below `cols`; a value that is not finite.
    pub fn new(
        rows: usize,
        cols: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Csr, FactoriseError> {
        let bad = |m| Err(FactoriseError::Malformed(m));
        let offsets = (rows.checked_add(1)).ok_or(FactoriseError::Overflow("rows + 1"))?;
        if indptr.len() != offsets || indptr[0] != 0 || indptr[rows] != indices.len() {
            return bad("indptr is not rows + 1 offsets from 0 to the entry count");
        }
        if indices.len() != data.len() {
            return bad("indices and data of different lengths");
        }
        // every offset is checked before any is used: nondecreasing from 0 to the entry count keeps each in range
        if indptr.windows(2).any(|w| w[0] > w[1]) {
            return bad("indptr decreases");
        }
        for r in 0..rows {
            let row = &indices[indptr[r]..indptr[r + 1]];
            if row.iter().any(|&c| c >= cols) || row.windows(2).any(|w| w[0] >= w[1]) {
                return bad("a row's columns are not strictly increasing below cols");
            }
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(FactoriseError::NotFinite);
        }
        Ok(Csr {
            rows,
            cols,
            indptr,
            indices,
            data,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The stored entries.
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    pub fn indptr(&self) -> &[usize] {
        &self.indptr
    }

    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// `A · X` for `X` dense `cols × k` row-major: `rows × k`, each output summed in stored order.
    fn mul(&self, x: &[f64], k: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.rows * k];
        for r in 0..self.rows {
            let o = &mut out[r * k..(r + 1) * k];
            for e in self.indptr[r]..self.indptr[r + 1] {
                let (c, v) = (self.indices[e], self.data[e]);
                for (oj, xj) in o.iter_mut().zip(&x[c * k..(c + 1) * k]) {
                    *oj += v * xj;
                }
            }
        }
        out
    }

    /// `Aᵀ · Y` for `Y` dense `rows × k` row-major: `cols × k`, accumulated in row order.
    fn t_mul(&self, y: &[f64], k: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.cols * k];
        for r in 0..self.rows {
            let yr = &y[r * k..(r + 1) * k];
            for e in self.indptr[r]..self.indptr[r + 1] {
                let (c, v) = (self.indices[e], self.data[e]);
                for (oj, yj) in out[c * k..(c + 1) * k].iter_mut().zip(yr) {
                    *oj += v * yj;
                }
            }
        }
        out
    }
}

/// The declared generator of the randomized SVD's test matrix: SplitMix64 for uniform bits, Box-Muller (the cosine
/// branch) for standard normal values. Its sequence is part of a factorisation's identity.
pub struct Gaussian {
    state: u64,
}

impl Gaussian {
    pub fn new(seed: u64) -> Gaussian {
        Gaussian { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in (0, 1]: 53 random bits, never 0 (the logarithm below needs it).
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// One standard normal value.
    pub fn sample(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// The caller's declared budget for [`truncated_svd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvdBudget {
    /// Extra columns of the range basis beyond the rank (the randomized method's oversampling).
    pub oversample: usize,
    /// Power iterations `(A Aᵀ)^q`, each re-orthonormalised.
    pub power_iters: usize,
    /// The test matrix's seed ([`Gaussian`]).
    pub seed: u64,
    /// The eigensolver's sweep limit ([`symmetric_eigen`]).
    pub max_sweeps: usize,
}

/// A truncated SVD: `u` is `rows × rank` row-major with orthonormal columns, `s` the singular values in descending
/// order.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    pub rank: usize,
    pub u: Vec<f64>,
    pub s: Vec<f64>,
}

/// Orthonormalises the `k` columns of the `m × k` row-major matrix `a` in place: modified Gram-Schmidt, applied twice
/// ("twice is enough"), columns in index order. A column whose norm falls to at most `RANK_TOLERANCE` times its
/// norm before projection is in the span of the earlier ones: it is set to zero (an oversampling column of a matrix
/// of lower rank). Refused ([`FactoriseError::RankDeficient`], naming the first lost column) when fewer than `need`
/// columns survive.
fn orthonormalise(a: &mut [f64], m: usize, k: usize, need: usize) -> Result<(), FactoriseError> {
    const RANK_TOLERANCE: f64 = 1e-10;
    let (mut kept, mut first_lost) = (0, None);
    for j in 0..k {
        let before = (0..m)
            .map(|i| a[i * k + j] * a[i * k + j])
            .sum::<f64>()
            .sqrt();
        for _pass in 0..2 {
            for p in 0..j {
                let d: f64 = (0..m).map(|i| a[i * k + p] * a[i * k + j]).sum();
                for i in 0..m {
                    a[i * k + j] -= d * a[i * k + p];
                }
            }
        }
        let norm = (0..m)
            .map(|i| a[i * k + j] * a[i * k + j])
            .sum::<f64>()
            .sqrt();
        if norm > RANK_TOLERANCE * before && norm > 0.0 {
            (0..m).for_each(|i| a[i * k + j] /= norm);
            kept += 1;
        } else {
            (0..m).for_each(|i| a[i * k + j] = 0.0);
            first_lost.get_or_insert(j);
        }
    }
    match first_lost {
        Some(column) if kept < need => Err(FactoriseError::RankDeficient { column }),
        _ => Ok(()),
    }
}

/// The eigen-decomposition of the symmetric `n × n` row-major matrix `a`: eigenvalues in descending order and the
/// eigenvectors as the columns of an `n × n` row-major matrix, by cyclic Jacobi rotations (in row-major pair order).
/// Converged when the off-diagonal mass is at most `OFF_TOLERANCE` times the matrix's; refused after `max_sweeps`
/// sweeps without converging. A non-symmetric input is the caller's error and is not checked beyond its length.
///
/// A matrix whose largest entry is beyond 2^±400 is solved scaled by a power of two (exact: every rotation and the
/// convergence test are those of the unscaled matrix) and its eigenvalues scaled back; at ordinary magnitudes nothing is
/// scaled, so the arithmetic is unchanged.
pub fn symmetric_eigen(
    a: &[f64],
    n: usize,
    max_sweeps: usize,
) -> Result<(Vec<f64>, Vec<f64>), FactoriseError> {
    if n.checked_mul(n).ok_or(FactoriseError::Overflow("n x n"))? != a.len() {
        return Err(FactoriseError::Malformed(
            "an eigenproblem that is not n x n",
        ));
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Err(FactoriseError::NotFinite);
    }
    let big = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if big > SCALE_ABOVE || (big > 0.0 && big < SCALE_BELOW) {
        let e = (big.log2().floor() as i32).clamp(-MAX_SCALE_EXP, MAX_SCALE_EXP);
        let (down, up) = (2.0_f64.powi(-e), 2.0_f64.powi(e));
        let scaled: Vec<f64> = a.iter().map(|x| x * down).collect();
        let (values, vectors) = jacobi(scaled, n, max_sweeps)?;
        let values: Vec<f64> = values.into_iter().map(|x| x * up).collect();
        // an eigenvalue past f64's range (the matrix's are finite, its spectrum need not be): refused, not inf
        if values.iter().any(|x| !x.is_finite()) {
            return Err(FactoriseError::NotFinite);
        }
        return Ok((values, vectors));
    }
    jacobi(a.to_vec(), n, max_sweeps)
}

/// Cyclic Jacobi on a checked `n × n` matrix (see [`symmetric_eigen`]).
fn jacobi(
    mut a: Vec<f64>,
    n: usize,
    max_sweeps: usize,
) -> Result<(Vec<f64>, Vec<f64>), FactoriseError> {
    const OFF_TOLERANCE: f64 = 1e-26;
    let mut v = vec![0.0; n * n];
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    let total: f64 = a.iter().map(|x| x * x).sum();
    let off = |a: &[f64]| -> f64 {
        (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j] * a[i * n + j])
            .sum()
    };
    let mut sweeps = 0;
    while off(&a) > OFF_TOLERANCE * total {
        if sweeps == max_sweeps {
            return Err(FactoriseError::NotConverged { sweeps });
        }
        sweeps += 1;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                // signum(+0.0) is 1: an equal diagonal rotates by π/4
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]).then(i.cmp(&j)));
    let values = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vectors = vec![0.0; n * n];
    for (c, &i) in order.iter().enumerate() {
        for r in 0..n {
            vectors[r * n + c] = v[r * n + i];
        }
    }
    Ok((values, vectors))
}

/// The rank-`rank` truncated SVD of `a` by the randomized range finder (Halko, Martinsson and Tropp 2011):
/// `Y = A Ω` with `Ω` a `cols × (rank + oversample)` Gaussian test matrix, `power_iters` re-orthonormalised power
/// iterations, `Q` an orthonormal basis of the range, then the exact eigen-decomposition of `B Bᵀ` for `B = Qᵀ A`
/// (small: `(rank + oversample)²`). `u = Q · eigenvectors`, `s = √eigenvalues`, both truncated to `rank`. The
/// basis is clamped to the smaller dimension. Negative eigenvalues from rounding are clamped to 0. Forming `B Bᵀ`
/// squares the condition number: singular values far below the largest lose relative accuracy, which the rank's
/// leading values do not need.
pub fn truncated_svd(a: &Csr, rank: usize, budget: &SvdBudget) -> Result<Svd, FactoriseError> {
    let (m, n) = (a.rows, a.cols);
    if rank == 0 || rank > m.min(n) {
        return Err(FactoriseError::Rank {
            rank,
            rows: m,
            cols: n,
        });
    }
    let k = (rank.checked_add(budget.oversample))
        .ok_or(FactoriseError::Overflow("rank + oversample"))?
        .min(m.min(n));
    // the working matrices are cols x k and rows x k: each must be a length a Vec<f64> can have
    for (dim, what) in [
        (n, "cols x (rank + oversample)"),
        (m, "rows x (rank + oversample)"),
    ] {
        match dim.checked_mul(k) {
            Some(len) if len <= MAX_VALUES => {}
            _ => return Err(FactoriseError::Overflow(what)),
        }
    }
    let mut g = Gaussian::new(budget.seed);
    let omega: Vec<f64> = (0..n * k).map(|_| g.sample()).collect();
    let mut q = a.mul(&omega, k);
    orthonormalise(&mut q, m, k, rank)?;
    for _ in 0..budget.power_iters {
        let mut z = a.t_mul(&q, k);
        orthonormalise(&mut z, n, k, rank)?;
        q = a.mul(&z, k);
        orthonormalise(&mut q, m, k, rank)?;
    }
    // B = Qᵀ A is k × n; B Bᵀ = Qᵀ A Aᵀ Q, formed as (Aᵀ Q)ᵀ (Aᵀ Q)
    let at_q = a.t_mul(&q, k);
    let mut bbt = vec![0.0; k * k];
    for c in 0..n {
        let row = &at_q[c * k..(c + 1) * k];
        for i in 0..k {
            for j in 0..k {
                bbt[i * k + j] += row[i] * row[j];
            }
        }
    }
    let (values, vectors) = symmetric_eigen(&bbt, k, budget.max_sweeps)?;
    let s: Vec<f64> = values[..rank].iter().map(|&l| l.max(0.0).sqrt()).collect();
    let mut u = vec![0.0; m * rank];
    for r in 0..m {
        for c in 0..rank {
            u[r * rank + c] = (0..k).map(|i| q[r * k + i] * vectors[i * k + c]).sum();
        }
    }
    // sign convention (scikit-learn's svd_flip on u): each column's largest-magnitude entry is positive, the first
    // such entry on a tie
    for c in 0..rank {
        let mut best = 0;
        for r in 1..m {
            if u[r * rank + c].abs() > u[best * rank + c].abs() {
                best = r;
            }
        }
        if u[best * rank + c] < 0.0 {
            (0..m).for_each(|r| u[r * rank + c] = -u[r * rank + c]);
        }
    }
    Ok(Svd { rank, u, s })
}

#[cfg(test)]
#[path = "factorise_tests.rs"]
mod tests;

/// The Cholesky factor `L` of a symmetric positive-definite `H = L Lᵀ` (`n x n`, row-major; only the lower
/// triangle of `H` is read), factored once and solved against any number of right-hand sides.
#[derive(Clone, Debug)]
pub struct Cholesky {
    n: usize,
    l: Vec<f64>,
}

impl Cholesky {
    /// Factors `h` (`n x n`). A pivot that is not positive (`h` not positive definite, or not finite) is refused,
    /// never clamped: a clamped pivot gives the solution of a different system.
    pub fn factor(h: &[f64], n: usize) -> Result<Self, FactoriseError> {
        if n.checked_mul(n) != Some(h.len()) {
            return Err(FactoriseError::Shape { n, got: h.len() });
        }
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = h[i * n + j];
                for k in 0..j {
                    s -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if !(s > 0.0 && s.is_finite()) {
                        return Err(FactoriseError::NotPositiveDefinite { row: i });
                    }
                    l[i * n + i] = s.sqrt();
                } else {
                    l[i * n + j] = s / l[j * n + j];
                }
            }
        }
        Ok(Cholesky { n, l })
    }

    /// The solution `x` of `H x = g`.
    pub fn solve(&self, g: &[f64]) -> Result<Vec<f64>, FactoriseError> {
        let (n, l) = (self.n, &self.l);
        if g.len() != n {
            return Err(FactoriseError::Shape { n, got: g.len() });
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut s = g[i];
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in i + 1..n {
                s -= l[k * n + i] * x[k];
            }
            x[i] = s / l[i * n + i];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(FactoriseError::NotFinite);
        }
        Ok(x)
    }
}
