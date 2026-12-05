//! Sparse tables in CSR form: row u holds (column, value) pairs.

/// A rows x cols table, CSR: row u's entries are `indices[indptr[u]..indptr[u + 1]]` with the
/// same range of `data`.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseRows {
    rows: usize,
    cols: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    data: Vec<f64>,
}

impl SparseRows {
    /// Validate and build: indptr has rows + 1 non-decreasing entries from 0 to nnz, every
    /// column index is below `cols`, and every value is finite. Columns within a row need not be
    /// sorted; a repeated column accumulates.
    pub fn new(
        rows: usize,
        cols: usize,
        indptr: Vec<usize>,
        indices: Vec<u32>,
        data: Vec<f64>,
    ) -> Result<Self, String> {
        if indptr.len() != rows + 1 {
            return Err(format!(
                "indptr has {} entries for {rows} rows",
                indptr.len()
            ));
        }
        if indptr[0] != 0 || indptr.windows(2).any(|w| w[1] < w[0]) {
            return Err("indptr must start at 0 and never decrease".into());
        }
        let nnz = indptr[rows];
        if indices.len() != nnz || data.len() != nnz {
            return Err(format!(
                "indptr ends at {nnz}; {} indices and {} values",
                indices.len(),
                data.len()
            ));
        }
        if let Some(&c) = indices.iter().find(|&&c| c as usize >= cols) {
            return Err(format!("column {c} outside 0..{cols}"));
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err("table values must be finite".into());
        }
        Ok(SparseRows {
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
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Row u as (columns, values).
    pub fn row(&self, u: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.indptr[u], self.indptr[u + 1]);
        (&self.indices[a..b], &self.data[a..b])
    }

    /// The mean of rows `us` (in the given order) as a dense vector over the columns: each
    /// column summed over the rows in order, then divided by their number. Empty: all zero.
    pub fn mean_of(&self, us: &[usize]) -> Vec<f64> {
        let mut acc = vec![0.0; self.cols];
        for &u in us {
            let (ix, v) = self.row(u);
            for (&c, &x) in ix.iter().zip(v) {
                acc[c as usize] += x;
            }
        }
        if !us.is_empty() {
            let n = us.len() as f64;
            acc.iter_mut().for_each(|a| *a /= n);
        }
        acc
    }

    /// The table's arrays (indptr, indices, data), for writing.
    pub fn parts(&self) -> (&[usize], &[u32], &[f64]) {
        (&self.indptr, &self.indices, &self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_means() {
        // 3 x 4: row 0 {1: 2, 3: -1}, row 1 {}, row 2 {1: 4, 0: 1}
        let t = SparseRows::new(
            3,
            4,
            vec![0, 2, 2, 4],
            vec![1, 3, 1, 0],
            vec![2.0, -1.0, 4.0, 1.0],
        )
        .unwrap();
        assert_eq!(t.row(1), (&[][..], &[][..]));
        assert_eq!(t.mean_of(&[0, 2]), vec![0.5, 3.0, 0.0, -0.5]);
        assert_eq!(t.mean_of(&[1]), vec![0.0; 4]);
        assert_eq!(t.mean_of(&[]), vec![0.0; 4]);
        assert_eq!(t.nnz(), 4);
    }

    #[test]
    fn malformed_tables_are_refused() {
        let ok = |p: Vec<usize>, i: Vec<u32>, d: Vec<f64>| SparseRows::new(2, 3, p, i, d);
        assert!(ok(vec![0, 1], vec![0], vec![1.0]).is_err()); // too few indptr entries
        assert!(ok(vec![1, 1, 1], vec![0], vec![1.0]).is_err()); // not from 0
        assert!(ok(vec![0, 2, 1], vec![0, 1], vec![1.0, 1.0]).is_err()); // decreasing
        assert!(ok(vec![0, 1, 2], vec![0], vec![1.0]).is_err()); // nnz mismatch
        assert!(ok(vec![0, 1, 1], vec![3], vec![1.0]).is_err()); // column out of range
        assert!(ok(vec![0, 1, 1], vec![0], vec![f64::INFINITY]).is_err());
        assert!(ok(vec![0, 1, 1], vec![2], vec![-0.5]).is_ok());
    }
}
