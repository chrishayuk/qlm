//! **Represent.** Token embeddings: what a node is, as a vector.

/// A row of `d` numbers for each token.
#[derive(Clone, Debug)]
pub struct Embeddings {
    d: usize,
    data: Vec<f64>,
}

impl Embeddings {
    pub fn dense(d: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len() % d.max(1), 0);
        Embeddings { d, data }
    }

    pub fn d(&self) -> usize {
        self.d
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.d
    }

    /// out += a · e(tok)
    pub fn axpy(&self, tok: usize, a: f64, out: &mut [f64]) {
        for (o, x) in out.iter_mut().zip(self.of(tok)) {
            *o += a * x;
        }
    }

    /// Every row in order, bit for bit. ([`Embeddings::row`] adds each number to zero, which loses the sign of a
    /// negative zero.)
    pub fn table(&self) -> &[f64] {
        &self.data
    }

    pub fn row(&self, tok: usize) -> Vec<f64> {
        let mut r = vec![0.0; self.d];
        self.axpy(tok, 1.0, &mut r);
        r
    }

    fn of(&self, tok: usize) -> &[f64] {
        &self.data[tok * self.d..(tok + 1) * self.d]
    }
}
