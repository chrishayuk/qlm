//! **Decode.** The vocabulary projection: logits x W[..D] + W[D] over V1 classes (words and
//! END), with exact log-probabilities ([`Readout`]). The same linear-softmax map's kernels and
//! its fitting objective and gradients, for an external optimiser, are in [`linear`].

pub mod linear;
pub mod rows;

#[derive(Clone, Debug, PartialEq)]
pub struct Readout {
    pub din: usize,
    pub v1: usize,
    pub w: Vec<f64>, // (din + 1) x v1, the last row the bias
}

impl Readout {
    pub fn logits(&self, x: &[f64], rows: usize) -> Vec<f64> {
        let mut z = vec![0.0; rows * self.v1];
        linear::logits_into(x, rows, self.din, &self.w, self.v1, &mut z);
        z
    }

    /// log p(y | x) for one state.
    pub fn log_prob(&self, x: &[f64], y: usize) -> f64 {
        let z = self.logits(x, 1);
        z[y] - logsumexp(&z)
    }

    /// Log-probabilities of `y` for states that differ from a recorded state only in columns
    /// `lo..din`: logits = z + dx W[lo..din], one batched product for all `rows` (dx is
    /// rows x (din - lo)). Cheaper than re-decoding when lo > 0.
    pub fn log_probs_delta(
        &self,
        z: &[f64],
        dx: &[f64],
        rows: usize,
        lo: usize,
        y: usize,
    ) -> Vec<f64> {
        let k = self.din - lo;
        assert_eq!(dx.len(), rows * k);
        assert_eq!(z.len(), self.v1);
        let mut out = vec![0.0; rows * self.v1];
        for r in 0..rows {
            out[r * self.v1..(r + 1) * self.v1].copy_from_slice(z);
        }
        if rows > 0 && k > 0 {
            let wsub = &self.w[lo * self.v1..self.din * self.v1];
            // SAFETY: dgemm reads dx as rows x k (row stride k, column stride 1): rows * k elements, asserted above;
            // wsub as k x v1 (row stride v1): exactly wsub.len() = (din - lo) * v1 = k * v1 elements, by the slice;
            // and writes out as rows x v1 (row stride v1): out.len() = rows * v1 by construction. The three
            // regions are distinct allocations (out is fresh), so the mutable one aliases neither input.
            unsafe {
                matrixmultiply::dgemm(
                    rows,
                    k,
                    self.v1,
                    1.0,
                    dx.as_ptr(),
                    k as isize,
                    1,
                    wsub.as_ptr(),
                    self.v1 as isize,
                    1,
                    1.0,
                    out.as_mut_ptr(),
                    self.v1 as isize,
                    1,
                );
            }
        }
        out.chunks(self.v1)
            .map(|row| row[y] - logsumexp(row))
            .collect()
    }

    /// Replace one class's column (din weights then the bias).
    pub fn set_column(&mut self, class: usize, col: &[f64]) {
        for (k, c) in col.iter().enumerate() {
            self.w[k * self.v1 + class] = *c;
        }
    }
}

pub fn logsumexp(z: &[f64]) -> f64 {
    let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    mx + z.iter().map(|x| (x - mx).exp()).sum::<f64>().ln()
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
