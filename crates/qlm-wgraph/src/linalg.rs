//! A small row-major matrix for dense node features: the maps of [`crate::dense_address::DenseBilinear`] and the
//! transformations whose results are written back with [`crate::Graph::set_dense`].
//!
//! It holds supplied numbers only. Where they come from (a fit, a factorisation, a fixture) is the caller's concern;
//! nothing here learns.

use crate::state::StateError;

/// A `rows × cols` matrix of finite `f64`, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// A matrix from its rows laid end to end. Refused: a zero dimension, a length other than `rows * cols`, a value
    /// that is not finite.
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, StateError> {
        if rows == 0 || cols == 0 {
            return Err(StateError::Malformed("a matrix with a zero dimension"));
        }
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(StateError::Malformed(
                "a matrix whose data is not rows * cols long",
            ));
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(StateError::Weight);
        }
        Ok(Matrix { rows, cols, data })
    }

    /// A matrix from a list of equal-length rows.
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self, StateError> {
        let cols = rows.first().map_or(0, |r| r.len());
        if rows.iter().any(|r| r.len() != cols) {
            return Err(StateError::Malformed("matrix rows of different lengths"));
        }
        Matrix::new(rows.len(), cols, rows.concat())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The values, row-major.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Row `i`.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// `v · M` (a row vector times the matrix): `out[c] = Σ_r v[r] M[r][c]`, summed in row order. `v` must be `rows`
    /// long.
    pub fn apply(&self, v: &[f64]) -> Result<Vec<f64>, StateError> {
        if v.len() != self.rows {
            return Err(StateError::Malformed(
                "a vector whose length is not the matrix's rows",
            ));
        }
        let mut out = vec![0.0; self.cols];
        for (r, &x) in v.iter().enumerate() {
            for (o, &m) in out.iter_mut().zip(self.row(r)) {
                *o += x * m;
            }
        }
        Ok(out)
    }
}

/// `a · b` over equal-length slices, summed in order.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Sum in numpy's order (pairwise, blocks of 8 below 128 terms), for parity with numpy
/// references where the order matters (the spelling kernel's normalisers, the comparison
/// norms).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |r, &x| r + x);
    }
    if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &a[i..] {
            res += x;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// log Σ exp(x): the one log-normaliser (E4). Empty or all −∞ gives −∞ (no mass); any +∞ gives +∞; a NaN gives
/// NaN. Finite inputs are summed in order after subtracting the maximum, so results are those every caller had.
pub fn logsumexp(xs: &[f64]) -> f64 {
    let mut group = [LogTotal::default()];
    LogTotal::reduce(&mut group, xs.iter().map(|&x| (0, x))).expect("one group");
    group[0].value()
}

/// Two scalars of scratch per group, including for a single logsumexp.
/// Read the result only after a successful reduction.
#[derive(Clone, Copy, Debug)]
pub struct LogTotal {
    peak: f64,
    sum: f64,
}

impl Default for LogTotal {
    fn default() -> Self {
        Self {
            peak: f64::NEG_INFINITY,
            sum: 0.,
        }
    }
}

impl LogTotal {
    /// Ordered log totals of interleaved groups. The caller supplies all
    /// storage and a repeatable row. Refuse out-of-range group ids and
    /// clear partial totals, including those from previous calls.
    pub fn reduce(
        groups: &mut [Self],
        terms: impl Iterator<Item = (usize, f64)> + Clone,
    ) -> Option<()> {
        groups.fill(Self::default());
        for (i, x) in terms.clone() {
            let Some(g) = groups.get_mut(i) else {
                groups.fill(Self::default());
                return None;
            };
            g.peak = g.peak.max(x);
        }
        for (i, x) in terms {
            let Some(g) = groups.get_mut(i) else {
                groups.fill(Self::default());
                return None;
            };
            if g.peak.is_finite() {
                g.sum += (x - g.peak).exp();
            } else if x.is_nan() {
                g.peak = f64::NAN;
            }
        }
        for g in groups {
            if g.peak.is_finite() {
                g.peak += g.sum.ln();
            }
        }
        Some(())
    }

    pub fn value(self) -> f64 {
        self.peak
    }
}

/// How an estimator totals its weights: in order, or in numpy's pairwise order ([`pairwise_sum`]) where a numpy
/// reference fixes the order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Total {
    InOrder,
    Pairwise,
}

impl Total {
    /// Sum in the declared arithmetic order. Empty input has zero mass.
    /// This is a floating-point sum, including propagation of nonfinite inputs.
    pub fn sum(self, weights: &[f64]) -> f64 {
        match self {
            Self::InOrder => weights.iter().sum(),
            Self::Pairwise => pairwise_sum(weights),
        }
    }
}

/// The softmax of `xs` at temperature `temp`: exp((x − max) / temp), each divided by their total. The one softmax
/// (E4). No alternatives is the empty distribution. `None` when there are alternatives but no mass to share (every
/// score −∞) or a score is +∞ or NaN: a caller says what that means, never a uniform or a guess. `temp` must be
/// positive and finite (`None` otherwise).
pub fn softmax(xs: &[f64], temp: f64, total: Total) -> Option<Vec<f64>> {
    if !(temp > 0.0 && temp.is_finite()) || xs.iter().any(|x| x.is_nan() || *x == f64::INFINITY) {
        return None;
    }
    if xs.is_empty() {
        return Some(Vec::new());
    }
    let m = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return None;
    }
    let mut e: Vec<f64> = xs.iter().map(|x| ((x - m) / temp).exp()).collect();
    let z = total.sum(&e);
    e.iter_mut().for_each(|w| *w /= z);
    Some(e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_order_is_part_of_the_result() {
        let terms = [1e18, 0., 1., 1., -1e18, 0., 1., 1.];
        assert_eq!(Total::InOrder.sum(&terms), 2.);
        assert_eq!(Total::Pairwise.sum(&terms), 0.);
        for t in [Total::InOrder, Total::Pairwise] {
            assert_eq!(t.sum(&[]), 0.);
            assert!(t.sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        }
    }

    #[test]
    fn grouped_totals_respect_order_empty_groups_and_atomic_refusal() {
        let mut out = [LogTotal::default(); 5];
        let x = [
            (1, -5.),
            (0, 4.),
            (1, -8.),
            (1, -2.),
            (3, f64::INFINITY),
            (4, f64::NAN),
        ];
        LogTotal::reduce(&mut out, x.into_iter()).unwrap();
        let expected = -2. + ((-3_f64).exp() + (-6_f64).exp() + 1.).ln();
        assert_eq!(out[0].value(), 4.);
        assert_eq!(out[1].value().to_bits(), expected.to_bits());
        assert_eq!(out[2].value(), f64::NEG_INFINITY);
        assert_eq!(out[3].value(), f64::INFINITY);
        assert!(out[4].value().is_nan());
        assert!(LogTotal::reduce(&mut out, [(0, 2.), (5, 3.)].into_iter()).is_none());
        assert!(out.iter().all(|g| g.value() == f64::NEG_INFINITY));
    }

    #[test]
    fn logsumexp_has_one_meaning_at_every_extreme() {
        let ninf = f64::NEG_INFINITY;
        assert_eq!(logsumexp(&[]), ninf);
        assert_eq!(logsumexp(&[ninf, ninf]), ninf);
        assert_eq!(logsumexp(&[0.0, f64::INFINITY]), f64::INFINITY);
        assert!(logsumexp(&[0.0, f64::NAN]).is_nan());
        assert!(logsumexp(&[ninf, f64::NAN]).is_nan());
        assert_eq!(logsumexp(&[ninf, 2.0]), 2.0);
        assert_eq!(logsumexp(&[0.0, 0.0]), std::f64::consts::LN_2);
        // large scores do not overflow
        assert!((logsumexp(&[1000.0, 1000.0]) - (1000.0 + std::f64::consts::LN_2)).abs() < 1e-9);
        // the order of the finite formula every caller used
        let z = [0.3, -1.2, 2.5];
        let m = 2.5f64;
        assert_eq!(
            logsumexp(&z),
            m + z.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
        );
    }

    #[test]
    fn softmax_refuses_rather_than_inventing_mass() {
        let ninf = f64::NEG_INFINITY;
        assert_eq!(softmax(&[], 1.0, Total::InOrder), Some(vec![]));
        assert_eq!(softmax(&[ninf, ninf], 1.0, Total::InOrder), None);
        assert_eq!(softmax(&[0.0, f64::INFINITY], 1.0, Total::InOrder), None);
        assert_eq!(softmax(&[0.0, f64::NAN], 1.0, Total::InOrder), None);
        assert_eq!(softmax(&[0.0], 0.0, Total::InOrder), None);
        assert_eq!(softmax(&[0.0], f64::INFINITY, Total::InOrder), None);
        assert_eq!(
            softmax(&[ninf, 0.0], 1.0, Total::InOrder),
            Some(vec![0.0, 1.0])
        );
        assert_eq!(
            softmax(&[1.0, 1.0], 2.0, Total::Pairwise),
            Some(vec![0.5, 0.5])
        );
        let p = softmax(&[0.1, 0.7, -0.4], 0.5, Total::InOrder).unwrap();
        let e: Vec<f64> = [0.1f64, 0.7, -0.4]
            .iter()
            .map(|x| ((x - 0.7) / 0.5).exp())
            .collect();
        let z: f64 = e.iter().sum();
        assert_eq!(p, e.iter().map(|w| w / z).collect::<Vec<_>>());
    }

    #[test]
    fn apply_is_a_row_vector_times_the_matrix() {
        let m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(m.apply(&[1.0, -1.0]).unwrap(), vec![-3.0, -3.0, -3.0]);
        assert_eq!(m.row(1), &[4.0, 5.0, 6.0]);
        assert!(m.apply(&[1.0]).is_err());
    }

    #[test]
    fn malformed_matrices_are_refused() {
        assert!(Matrix::new(0, 2, vec![]).is_err());
        assert!(Matrix::new(2, 2, vec![1.0; 3]).is_err());
        assert_eq!(Matrix::new(1, 1, vec![f64::NAN]), Err(StateError::Weight));
        assert!(Matrix::from_rows(&[vec![1.0], vec![1.0, 2.0]]).is_err());
        assert!(Matrix::from_rows(&[]).is_err());
        let m = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        assert_eq!(
            (m.rows(), m.cols(), m.data()),
            (2, 2, &[1.0, 2.0, 3.0, 4.0][..])
        );
    }
}
