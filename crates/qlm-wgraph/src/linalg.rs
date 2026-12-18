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

#[cfg(test)]
mod tests {
    use super::*;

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
