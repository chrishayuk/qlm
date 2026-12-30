//! **Represent.** Token embeddings: what a node is, as a vector.
//!
//! Dense rows, or sparse rows (CSR) for sparse codes. Both give identical results: a sparse
//! row skips only exact zeros.
use std::borrow::Cow;

#[derive(Clone, Debug)]
pub enum Embeddings {
    Dense {
        d: usize,
        data: Vec<f64>,
    },
    Sparse {
        d: usize,
        indptr: Vec<usize>,
        idx: Vec<u32>,
        val: Vec<f64>,
    },
}

impl Embeddings {
    pub fn dense(d: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len() % d.max(1), 0);
        Embeddings::Dense { d, data }
    }

    /// Sparse storage of a dense matrix (exact zeros dropped).
    pub fn sparse_from_dense(d: usize, data: &[f64]) -> Self {
        let mut indptr = vec![0];
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        for row in data.chunks(d) {
            for (k, &x) in row.iter().enumerate() {
                if x != 0.0 {
                    idx.push(k as u32);
                    val.push(x);
                }
            }
            indptr.push(idx.len());
        }
        Embeddings::Sparse {
            d,
            indptr,
            idx,
            val,
        }
    }

    /// The same embeddings in sparse storage.
    pub fn to_sparse(&self) -> Self {
        match self {
            Embeddings::Dense { d, data } => Embeddings::sparse_from_dense(*d, data),
            s => s.clone(),
        }
    }

    pub fn d(&self) -> usize {
        match self {
            Embeddings::Dense { d, .. } | Embeddings::Sparse { d, .. } => *d,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Embeddings::Dense { d, data } => data.len() / d,
            Embeddings::Sparse { indptr, .. } => indptr.len() - 1,
        }
    }

    pub fn is_sparse(&self) -> bool {
        matches!(self, Embeddings::Sparse { .. })
    }

    /// Stored values (all entries for dense storage).
    pub fn nnz(&self) -> usize {
        match self {
            Embeddings::Dense { data, .. } => data.len(),
            Embeddings::Sparse { val, .. } => val.len(),
        }
    }

    /// out += a · e(tok)
    pub fn axpy(&self, tok: usize, a: f64, out: &mut [f64]) {
        match self {
            Embeddings::Dense { d, data } => {
                for (o, x) in out.iter_mut().zip(&data[tok * d..(tok + 1) * d]) {
                    *o += a * x;
                }
            }
            Embeddings::Sparse {
                indptr, idx, val, ..
            } => {
                for p in indptr[tok]..indptr[tok + 1] {
                    out[idx[p] as usize] += a * val[p];
                }
            }
        }
    }

    /// Every row in order, bit for bit as a dense table holds them. ([`Embeddings::row`] adds each number to zero, which
    /// loses the sign of a negative zero.)
    pub fn table(&self) -> Cow<'_, [f64]> {
        match self {
            Embeddings::Dense { data, .. } => data.as_slice().into(),
            _ => (0..self.rows()).flat_map(|r| self.row(r)).collect(),
        }
    }

    pub fn row(&self, tok: usize) -> Vec<f64> {
        let mut r = vec![0.0; self.d()];
        self.axpy(tok, 1.0, &mut r);
        r
    }
}
